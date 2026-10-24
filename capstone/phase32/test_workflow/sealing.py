"""Per-query authenticated hybrid encryption; private key never goes to Kaggle."""
import base64,hashlib,io,json,os,struct,zipfile
from pathlib import Path
import torch
from cryptography.hazmat.primitives import hashes,serialization
from cryptography.hazmat.primitives.asymmetric import padding,rsa
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
MAGIC=b'MATH4995-SEALED-TEST-V1\n'

def digest(data):return hashlib.sha256(data).hexdigest()
def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':')).encode()
def keypair(private_path,public_path):
    private_path,public_path=Path(private_path),Path(public_path)
    if private_path.exists() or public_path.exists():raise ValueError('Never replace an existing sealing key')
    private_path.parent.mkdir(parents=True,exist_ok=True);private_path.parent.chmod(0o700)
    key=rsa.generate_private_key(public_exponent=65537,key_size=3072)
    raw=key.private_bytes(serialization.Encoding.PEM,serialization.PrivateFormat.PKCS8,serialization.NoEncryption())
    fd=os.open(private_path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,'wb') as f:f.write(raw)
    public_path.parent.mkdir(parents=True,exist_ok=True);public_path.write_bytes(key.public_key().public_bytes(serialization.Encoding.PEM,serialization.PublicFormat.SubjectPublicKeyInfo))
    return digest(public_path.read_bytes())
def payload(record,tensors):
    buffer=io.BytesIO();states=io.BytesIO();torch.save(tensors,states)
    with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('record.json',canonical(record));z.writestr('states.pt',states.getvalue())
    return buffer.getvalue()
def unpack(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if z.namelist()!=['record.json','states.pt'] or z.testzip() is not None:raise ValueError('Sealed payload structure')
        return json.loads(z.read('record.json')),torch.load(io.BytesIO(z.read('states.pt')),map_location='cpu',weights_only=True)
def seal(raw,public_pem,binding):
    key=serialization.load_pem_public_key(public_pem);secret=AESGCM.generate_key(bit_length=256);nonce=os.urandom(12)
    wrapped=key.encrypt(secret,padding.OAEP(mgf=padding.MGF1(hashes.SHA256()),algorithm=hashes.SHA256(),label=MAGIC))
    header=canonical({'version':1,'binding':binding,'public_key_sha256':digest(public_pem),'nonce':base64.b64encode(nonce).decode(),'wrapped_key':base64.b64encode(wrapped).decode()})
    encrypted=AESGCM(secret).encrypt(nonce,raw,header)
    return MAGIC+struct.pack('>I',len(header))+header+encrypted
def header(blob):
    if not blob.startswith(MAGIC) or len(blob)<len(MAGIC)+4:raise ValueError('Sealed format')
    length=struct.unpack('>I',blob[len(MAGIC):len(MAGIC)+4])[0]
    if not 0<length<65536 or len(blob)<len(MAGIC)+4+length+16:raise ValueError('Sealed header length')
    raw=blob[len(MAGIC)+4:len(MAGIC)+4+length];return json.loads(raw),raw,blob[len(MAGIC)+4+length:]
def unseal(blob,private_pem,expected_binding):
    info,raw,encrypted=header(blob)
    if info['binding']!=expected_binding:raise ValueError('Query/run/lock binding mismatch')
    key=serialization.load_pem_private_key(private_pem,password=None);public=key.public_key().public_bytes(serialization.Encoding.PEM,serialization.PublicFormat.SubjectPublicKeyInfo)
    if digest(public)!=info['public_key_sha256']:raise ValueError('Wrong private key')
    secret=key.decrypt(base64.b64decode(info['wrapped_key']),padding.OAEP(mgf=padding.MGF1(hashes.SHA256()),algorithm=hashes.SHA256(),label=MAGIC))
    return AESGCM(secret).decrypt(base64.b64decode(info['nonce']),encrypted,raw)
