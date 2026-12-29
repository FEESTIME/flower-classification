"""Train an image classifier using HOG and spatial color histograms."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from PIL import Image, ImageFile, ImageOps
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib

ImageFile.LOAD_TRUNCATED_IMAGES = False
SIZE = 96

def extract(image):
    rgb = np.asarray(ImageOps.fit(image.convert("RGB"), (SIZE,SIZE)), dtype=np.float32) / 255
    gray = rgb @ np.array([.299,.587,.114], dtype=np.float32)
    gy,gx=np.gradient(gray)
    mag=np.hypot(gx,gy)
    angle=(np.arctan2(gy,gx) % np.pi) * (9/np.pi)
    bins=np.minimum(angle.astype(int),8)
    yy,xx=np.indices(gray.shape)
    cells=(yy//8)*12+(xx//8)
    hist=np.bincount((cells*9+bins).ravel(), weights=mag.ravel(), minlength=12*12*9).reshape(12,12,9)
    blocks=np.stack([hist[:-1,:-1],hist[1:,:-1],hist[:-1,1:],hist[1:,1:]],axis=2).reshape(11,11,-1)
    blocks=blocks/np.sqrt((blocks**2).sum(axis=2,keepdims=True)+1e-6)
    colors=[]
    for row in range(2):
        for col in range(2):
            patch=rgb[row*48:(row+1)*48,col*48:(col+1)*48]
            for channel in range(3):
                h,_=np.histogram(patch[:,:,channel],bins=12,range=(0,1))
                colors.extend(h/h.sum())
    return np.concatenate([blocks.ravel(),np.asarray(colors)]).astype(np.float32)

def train(data, output, limit):
    output.mkdir(parents=True,exist_ok=True)
    classes=sorted(p.name for p in data.iterdir() if p.is_dir() and not p.name.startswith("."))
    if len(classes)<2: raise ValueError("Expected at least two class folders")
    rng=np.random.default_rng(42)
    X=[]; y=[]; seen=set(); skipped=0
    for label,cls in enumerate(classes):
        files=sorted(p for p in (data/cls).iterdir() if p.suffix.lower() in {".jpg",".jpeg",".png",".bmp",".webp"})
        rng.shuffle(files)
        if limit: files=files[:limit]
        for p in files:
            try:
                digest=hashlib.sha256(p.read_bytes()).digest()
                if digest in seen: skipped+=1; continue
                with Image.open(p) as im: f=extract(im)
                seen.add(digest); X.append(f); y.append(label)
            except (OSError,ValueError): skipped+=1
        print(cls, sum(v==label for v in y), flush=True)
    X=np.asarray(X); y=np.asarray(y)
    a,b,c,d=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    baseline=DummyClassifier(strategy="most_frequent").fit(a,c)
    model=make_pipeline(StandardScaler(),LinearSVC(C=.01,dual="auto",max_iter=5000,random_state=42))
    model.fit(a,c)
    pred=model.predict(b)
    result={"classes":classes,"usable":len(y),"skipped":skipped,"train":len(c),"test":len(d),
       "baseline_accuracy":accuracy_score(d,baseline.predict(b)),"accuracy":accuracy_score(d,pred),
       "macro_f1":f1_score(d,pred,average="macro"),"class_counts":dict(zip(classes,np.bincount(y).tolist()))}
    (output/"metrics.json").write_text(json.dumps(result,indent=2))
    (output/"classification.txt").write_text(classification_report(d,pred,labels=list(range(len(classes))),target_names=classes,zero_division=0))
    ConfusionMatrixDisplay(confusion_matrix(d,pred,labels=list(range(len(classes)))),display_labels=classes).plot(cmap="Blues",xticks_rotation=35)
    plt.tight_layout(); plt.savefig(output/"confusion.png",dpi=150); plt.close()
    joblib.dump({"model":model,"classes":classes},output/"classifier.joblib")
    print(json.dumps(result,indent=2),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--output",type=Path,default=Path(__file__).resolve().parent/"results")
    p.add_argument("--limit",type=int,default=0,help="Maximum sampled images per class, 0 uses all")
    args=p.parse_args()
    train(args.data,args.output,args.limit)
