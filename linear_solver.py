import cv2
import numpy as np
import torch
import torch.nn as nn
import sympy as sp
import re
import math

ARITH = '0123456789-+'
LINEAR = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-+='
TERM = r'(?:\d*[a-z]|\d+)'
SIDE = rf'[+-]?{TERM}(?:[+-]{TERM})*'
ARITH_PATTERN = r'[+-]?\d+(?:[+-]\d+)+'

class CNN(nn.Module):
    def __init__(self, linear=False):
        super().__init__()
        layers = [nn.Conv2d(1,32,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
                  nn.Conv2d(32,64,3,padding=1), nn.ReLU(), nn.MaxPool2d(2)]
        if linear:
            layers += [nn.Conv2d(64,128,3,padding=1), nn.ReLU(), nn.Flatten(),
                       nn.Linear(128*7*7,256), nn.ReLU(), nn.Dropout(.3), nn.Linear(256,65)]
        else:
            layers += [nn.Flatten(), nn.Linear(64*7*7,128), nn.ReLU(), nn.Dropout(.2), nn.Linear(128,12)]
        self.network = nn.Sequential(*layers)
    def forward(self,x):
        return self.network(x)

def prepare(character, center_mass=False):
    h,w = character.shape
    scale = 20/max(h,w)
    nw,nh = max(1,round(w*scale)),max(1,round(h*scale))
    resized = cv2.resize(character,(nw,nh),interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((28,28),np.uint8)
    x,y = (28-nw)//2,(28-nh)//2
    canvas[y:y+nh,x:x+nw] = resized
    if center_mass:
        m = cv2.moments(canvas)
        if m['m00']:
            matrix = np.float32([[1,0,13.5-m['m10']/m['m00']],[0,1,13.5-m['m01']/m['m00']]])
            canvas = cv2.warpAffine(canvas,matrix,(28,28))
    return torch.from_numpy(canvas).float()[None,None]/255

def segment(image):
    _,binary = cv2.threshold(image,127,255,cv2.THRESH_BINARY_INV)
    height,width = binary.shape
    n,labels,stats,_ = cv2.connectedComponentsWithStats(binary,connectivity=8)
    clean = np.zeros_like(binary)
    for i in range(1,n):
        x,y,w,h,area = stats[i]
        if area<10 or x<=2 or y<=2 or x+w>=width-2 or y+h>=height-2 or h>height*.85:
            continue
        clean[labels==i]=255
    closed = cv2.morphologyEx(clean,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_RECT,(5,1)))
    projection = np.any(closed>0,axis=0)
    edges = np.flatnonzero(np.diff(np.r_[False,projection,False]))
    chars=[]
    for x1,x2 in zip(edges[::2],edges[1::2]):
        region=clean[:,x1:x2]
        points=cv2.findNonZero(region)
        if points is None: continue
        x,y,w,h=cv2.boundingRect(points)
        crop=region[y:y+h,x:x+w]
        if cv2.countNonZero(crop)>=30:
            chars.append((crop,x1+x,y,w,h))
    return clean,chars

def predict(crop, arithmetic, linear):
    with torch.no_grad():
        a=dict(zip(ARITH,torch.softmax(arithmetic(prepare(crop)),1)[0].tolist()))
        l=dict(zip(LINEAR,torch.softmax(linear(prepare(crop,True)),1)[0].tolist()))
    mass=sum(l[s] for s in ARITH)
    scores={s:l[s]+l[s.upper()] for s in 'abcdefghijklmnopqrstuvwxyz'}
    scores.update({s:.5*l[s]+.5*mass*a[s] for s in ARITH})
    scores['=']=l['=']
    return scores,a

def valid(text, equation):
    if not equation: return bool(re.fullmatch(ARITH_PATTERN,text))
    if text.count('=')!=1 or len(set(re.findall('[a-z]',text)))!=1: return False
    return all(re.fullmatch(SIDE,s) for s in text.split('='))

def prefix_ok(text,equation):
    if not equation and ('=' in text or re.search('[a-z]',text)): return False
    if text.startswith('=') or text.count('=')>1: return False
    if len(set(re.findall('[a-z]',text)))>1: return False
    if re.search(r'[a-z][a-z0-9]|[+-][+\-=]',text): return False
    return True

def decode(scores,equation):
    beam=[('',0.)]
    for row in scores:
        # Retain all classes so second-best digits are not discarded.
        next_beam=[]
        for prefix,score in beam:
            for symbol,p in row.items():
                if p<1e-8: continue
                text=prefix+symbol
                if prefix_ok(text,equation):
                    next_beam.append((text,score+math.log(p)))
        beam=sorted(next_beam,key=lambda v:v[1],reverse=True)[:1000]
    return [(s,p) for s,p in beam if valid(s,equation)]

def solve(text):
    text=re.sub(r'\s+','',text).lower()
    equation='=' in text
    if not valid(text,equation): return 'Invalid expression'
    if not equation: return str(sum(map(int,re.findall(r'[+-]?\d+',text))))
    variable=sp.Symbol(re.search('[a-z]',text).group())
    def parse(side):
        result=sp.Integer(0)
        for term in re.findall(r'[+-]?(?:\d*[a-z]|\d+)',side):
            if term[-1].isalpha():
                c=term[:-1]
                result+=({'':1,'+':1,'-':-1}[c] if c in ('','+','-') else int(c))*variable
            else: result+=int(term)
        return result
    left,right=text.split('=')
    diff=sp.expand(parse(left)-parse(right))
    if diff==0: return 'Infinite solutions'
    solutions=sp.solve(diff,variable)
    return f'{variable} = {solutions[0]}' if solutions else 'No solution'

def main():
    arithmetic,linear=CNN(),CNN(True)
    for model,path in [(arithmetic,'arithmetic_cnn.pth'),(linear,'linear_cnn_v3.pth')]:
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        model.eval()
    image=cv2.imread('processed.png',0)
    if image is None: raise FileNotFoundError('processed.png not found')
    clean,chars=segment(image)
    print('Characters detected:',len(chars))
    if not chars: return
    rows,arows=[],[]
    for i,(crop,*_) in enumerate(chars):
        scores,a=predict(crop,arithmetic,linear)
        rows.append(scores); arows.append(a)
        print(f'Character {i+1}:',[(s,round(p*100,2)) for s,p in sorted(scores.items(),key=lambda v:v[1],reverse=True)[:3]])
    raw=''.join(max(r,key=r.get) for r in rows)
    print('Raw CNN prediction:',raw)
    eq=max(r['='] for r in rows)
    if .1<eq<.5:
        equation=input('Linear equation? (y/n): ').strip().lower()=='y'
    else: equation=eq>=.5
    used=rows if equation else arows
    results=decode(used,equation)
    expression=results[0][0] if results else ''
    print('Grammar-corrected prediction:',expression or 'None')
    # Always confirm a changed prediction; also confirm weak or close alternatives.
    baseline=raw if equation else ''.join(max(r,key=r.get) for r in arows)
    uncertain=(not expression or expression!=baseline or
               any(r.get(s,0)<.65 for r,s in zip(used,expression)) or
               (len(results)>1 and results[0][1]-results[1][1]<1.0))
    if uncertain:
        for i,(s,_) in enumerate(results[:5],1): print(f'{i}. {s}')
        choice=input('Enter option number, type correct expression, or Enter to cancel: ').strip()
        if choice.isdigit() and 1<=int(choice)<=min(5,len(results)):
            expression=results[int(choice)-1][0]
        else: expression=re.sub(r'\s+','',choice).lower()
    answer=solve(expression) if expression else 'Capture again'
    print('Final expression:',expression)
    print('Answer:',answer)
    output=cv2.cvtColor(cv2.bitwise_not(clean),cv2.COLOR_GRAY2BGR)
    for i,(_,x,y,w,h) in enumerate(chars):
        cv2.rectangle(output,(x,y),(x+w,y+h),(0,255,0),2)
        # Only label boxes when expression length matches segmentation.
        if len(expression)==len(chars):
            cv2.putText(output,expression[i],(x,max(15,y-10)),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,0,255),2)
    h,w=output.shape[:2]
    result=cv2.copyMakeBorder(output,0,110,0,max(0,750-w),cv2.BORDER_CONSTANT,value=(255,255,255))
    cv2.putText(result,'Equation: '+expression,(15,h+35),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,0),2)
    cv2.putText(result,'Answer: '+answer,(15,h+75),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,120,0),2)
    cv2.imshow('Neuro-Symbolic Solver V2',result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__=='__main__':
    main()
