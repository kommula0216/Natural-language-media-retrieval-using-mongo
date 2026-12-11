import os, re, io, tempfile, time
from datetime import datetime, timezone
import numpy as np
from PIL import Image
from pymongo import MongoClient
import gridfs
from dotenv import load_dotenv
load_dotenv()

def connect():
    client=MongoClient(os.getenv('MONGO_URI','mongodb://localhost:27017'),serverSelectionTimeoutMS=4000)
    client.admin.command('ping')
    db=client[os.getenv('MONGO_DB','media_retrieval_db')]
    db.media_metadata.create_index('media_type')
    db.media_metadata.create_index([('filename','text'),('description','text')])
    db.media_metadata.create_index('content_dates')
    db.media_metadata.create_index('sha256')
    return db,gridfs.GridFS(db)

class Encoder:
    def __init__(self):
        from transformers import CLIPModel, CLIPProcessor
        self.model=CLIPModel.from_pretrained('openai/clip-vit-base-patch32').eval()
        self.processor=CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')
    def encode(self, images=None, text=None):
        import torch
        with torch.inference_mode():
            if images is not None:
                x=self.model.get_image_features(**self.processor(images=images,return_tensors='pt'))
            else:
                x=self.model.get_text_features(**self.processor(text=[text],return_tensors='pt',truncation=True))
            if not isinstance(x,torch.Tensor): x=x.pooler_output
            return torch.nn.functional.normalize(x,dim=-1).cpu().numpy()

def extract(data,kind,filename):
    if kind=='image':
        with Image.open(io.BytesIO(data)) as im: return [im.convert('RGB')]
    import cv2
    with tempfile.TemporaryDirectory() as d:
        path=os.path.join(d,'video'+os.path.splitext(filename)[1]); open(path,'wb').write(data)
        cap=cv2.VideoCapture(path); frames=[]
        try:
            count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            for pos in np.linspace(0,max(0,count-1),min(12,max(1,count)),dtype=int):
                cap.set(cv2.CAP_PROP_POS_FRAMES,int(pos)); ok,frame=cap.read()
                if ok: frames.append(Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)))
        finally: cap.release()
    if not frames: raise ValueError('No readable video frames')
    return frames

import hashlib, shutil
from pathlib import Path

def ocr_ready():
    import pytesseract
    path=shutil.which('tesseract') or os.getenv('TESSERACT_CMD')
    if not path:
        candidate=Path(os.environ.get('ProgramFiles',r'C:\Program Files'))/'Tesseract-OCR'/'tesseract.exe'
        if candidate.exists(): path=str(candidate)
    if path: pytesseract.pytesseract.tesseract_cmd=path
    pytesseract.get_tesseract_version()
    return pytesseract

def dates(text):
    found=set()
    for m in re.finditer(r'(?<!\d)(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?!\d)',text):
        try: found.add(datetime(*map(int,m.groups())).date().isoformat())
        except ValueError: pass
    return sorted(found)

def enrich(data,kind,filename,frames=None):
    ocr=ocr_ready()
    frames=frames if frames is not None else extract(data,kind,filename)
    texts=[]
    for frame in frames:
        im=frame.copy(); im.thumbnail((2200,2200))
        if im.width<1000: im=im.resize((im.width*2,im.height*2))
        texts.append(ocr.image_to_string(im,config='--psm 6',timeout=45))
    text='\n'.join(texts)
    # Prefer explicitly labelled dates for receipts, not unrelated dates elsewhere.
    labelled='\n'.join(line for line in text.splitlines() if re.search(r'\b(?:date|issued)\s*[: ]',line,re.I))
    bill=bool(re.search(r'\b(?:invoice|receipt|bill\s*(?:no|number)|total\s*[:$]|amount due)\b',text,re.I) or (re.search(r'\btotal\b',text,re.I) and re.search(r'\b(?:price|payment|item)\b',text,re.I)))
    return dict(ocr_text=text,content_dates=dates(labelled or text),is_bill=bill,sha256=hashlib.sha256(data).hexdigest(),search_version=2)

def reindex(db,fs,progress=lambda *args:None):
    docs=list(db.media_metadata.find({'search_version':{'$ne':2}}, {'gridfs_id':1,'filename':1,'media_type':1}))
    errors=[]
    ocr_ready()
    for i,d in enumerate(docs):
        try:
            data=fs.get(d['gridfs_id']).read()
            db.media_metadata.update_one({'_id':d['_id']},{'$set':enrich(data,d['media_type'],d['filename'])})
        except Exception as e: errors.append(f"{d['filename']}: {e}")
        progress(i+1,len(docs))
    return errors

def store(db,fs,encoder,data,filename,kind,description):
    if len(data)>100*1024**2: raise ValueError('Maximum file size is 100 MiB')
    digest=hashlib.sha256(data).hexdigest()
    if db.media_metadata.find_one({'sha256':digest}): raise ValueError('Identical file already stored')
    frames=extract(data,kind,filename); vectors=encoder.encode(images=frames).tolist()
    extra=enrich(data,kind,filename,frames)
    fid=fs.put(data,filename=filename)
    try:
        db.media_metadata.insert_one(dict(filename=filename,media_type=kind,description=description,gridfs_id=fid,embeddings=vectors,file_size=len(data),uploaded_at=datetime.now(timezone.utc),**extra))
    except Exception:
        fs.delete(fid); raise

def parse(query):
    q=query.lower(); image=bool(re.search(r'\b(images?|pictures?|photos?)\b',q)); video=bool(re.search(r'\b(videos?|clips?)\b',q))
    kind='image' if image and not video else 'video' if video and not image else None
    stop=set('show me find retrieve search for all the a an of with images image pictures picture photos photo videos video clips clip please on date dated from containing contains text in'.split())
    phrase=re.sub(r'\d{4}[-/.]\d{1,2}[-/.]\d{1,2}',' ',q)
    words=[w for w in re.findall(r'\w+',phrase) if w not in stop]
    return kind,' '.join(words)

def search(db,encoder,query,mode='Hybrid',limit=10,kind=None):
    start=time.perf_counter(); inferred,phrase=parse(query); kind=kind or inferred
    filt={'media_type':kind} if kind else {}
    ds=dates(query); bill=bool(re.search(r'\b(bills?|invoices?|receipts?)\b',query,re.I))
    if ds: filt['content_dates']={'$all':ds}
    if bill: filt['is_bill']=True
    phrase=re.sub(r'\b(bills?|invoices?|receipts?)\b',' ',phrase).strip()
    exact=bool(ds or bill)
    vec=encoder.encode(text=phrase)[0] if phrase and mode!='Metadata' and not exact else None
    terms=set(phrase.split()); ranked=[]
    for doc in db.media_metadata.find(filt):
        text=' '.join(str(doc.get(k,'')) for k in ('filename','description','ocr_text')).lower()
        tokens=set(re.findall(r'\w+',text)); lexical=len(terms & tokens)/max(1,len(terms))
        semantic=float(np.max(np.asarray(doc['embeddings'])@vec)) if vec is not None else 0
        if exact or mode=='Metadata':
            if terms and lexical<1: continue
            score=lexical if terms else 1.0
        elif not phrase: score=1.0
        elif mode=='Semantic':
            if semantic<.23: continue
            score=semantic
        else:
            if semantic<.23 and lexical<.5: continue
            score=.65*semantic+.35*lexical
        ranked.append((score,doc))
    ranked.sort(key=lambda x:x[0],reverse=True)
    unique=[]; seen=set()
    for score,doc in ranked:
        key=doc.get('sha256') or str(doc['gridfs_id'])
        if key in seen: continue
        seen.add(key); unique.append((score,doc))
    return unique[:limit],(time.perf_counter()-start)*1000
