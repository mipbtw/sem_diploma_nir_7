import argparse
import math
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from PIL import Image

def _field(rng,shape,sigma):
    a=ndi.gaussian_filter(rng.normal(size=shape),sigma,mode='reflect')
    a-=a.mean();a/=max(a.std(),1e-8)
    return np.tanh(a/2)*2

def _distance(mask):
    return ndi.distance_transform_edt(mask)-ndi.distance_transform_edt(~mask)

def _rough(mask,rng,amplitude,scale):
    if not mask.any() or mask.all():return mask.copy()
    signed=_distance(mask)
    return signed+amplitude*_field(rng,mask.shape,scale)>0

def _stroke(shape,p,q,width):
    yy,xx=np.ogrid[:shape[0],:shape[1]]
    vx,vy=q[0]-p[0],q[1]-p[1]
    t=np.clip(((xx-p[0])*vx+(yy-p[1])*vy)/(vx*vx+vy*vy+1e-8),0,1)
    return (xx-p[0]-t*vx)**2+(yy-p[1]-t*vy)**2<=(width/2)**2

def geometry_tracks(size,rng):
    scale=size/512;mask=np.zeros((size,size),bool)
    if rng.random()<.60:
        rows=int(rng.integers(1,4));columns=int(rng.integers(2,13))
        gap=size/(columns+rng.uniform(1,4));width=min(gap*.55,rng.uniform(6,29)*scale)
        x0=rng.uniform(-gap,gap)
        for row in range(rows):
            cy=(row+.5)*size/rows+rng.normal(0,size*.05)
            length=size/rows*rng.uniform(.55,1.65)
            for col in range(columns):
                x=x0+col*gap+rng.normal(0,gap*.05)
                p=(x,cy-length/2);q=(x+rng.normal(0,3*scale),cy+length/2)
                w=width*rng.uniform(.7,1.3);mask|=_stroke(mask.shape,p,q,w)
                if col and rng.random()<.22:
                    y=cy+rng.uniform(-.4,.4)*length
                    mask|=_stroke(mask.shape,(x-gap,y),(x,y),max(1,w*rng.uniform(.3,1)))
    else:
        for _ in range(int(rng.integers(3,14))):
            x,y=rng.uniform(-.1,1.1,2)*size
            width=rng.uniform(5,25)*scale
            for segment in range(int(rng.integers(1,5))):
                length=rng.uniform(.10,.55)*size*rng.choice([-1,1])
                p=(x,y)
                if segment%2:x+=length
                else:y+=length
                q=(x,y);mask|=_stroke(mask.shape,p,q,width)
    mask=_rough(mask,rng,rng.uniform(.4,2.1)*scale,max(.55,rng.uniform(1,4)*scale))
    if mask.any() and rng.random()<.25:
        y=int(rng.integers(0,size));h=max(1,int(rng.integers(1,5)*scale))
        mask[y:min(size,y+h),:]=False
    rotation=int(rng.integers(0,4)) if rng.random()<.25 else 0
    mask=np.rot90(mask,rotation).copy()
    return mask


def render(mask, rng):
    size = mask.shape[0]
    shape = mask.shape
    heavy = rng.random() < .5
    background = rng.uniform(25, 95)
    body = background + (rng.uniform(12, 55) if heavy else rng.uniform(35, 100))
    sigma = rng.uniform(.20, 1.8)
    edge_sigma = rng.uniform(.5, 1.5)
    noise_bg = rng.uniform(35, 78) if heavy else rng.uniform(5, 22)
    noise_body = noise_bg * rng.uniform(.65, 1.35)
    rim = rng.uniform(0, 20) if rng.random() < .25 else 0.
    texture_sigma = rng.uniform(.35, .85)
    occupancy=ndi.gaussian_filter(mask.astype(float),max(.1,sigma),mode='nearest')
    signed=_distance(mask) if mask.any() and not mask.all() else np.full(shape,1000.)
    envelope=np.exp(-.5*((np.abs(signed)-1)/max(.2,edge_sigma))**2) if mask.any() and not mask.all() else np.zeros(shape)
    illum=_field(rng,shape,max(2,size*rng.uniform(.025,.10)))*rng.uniform(1,9)
    signal=background+(body-background)*occupancy+rim*envelope+illum
    grain=_field(rng,shape,max(.2,texture_sigma));white=rng.normal(size=shape)
    mix=rng.uniform(.25,.75);noise=(mix*white+math.sqrt(1-mix*mix)*grain)
    std=noise_bg*(1-occupancy)+noise_body*occupancy
    signal+=std*noise
    if rng.random()<.2:
        row=ndi.gaussian_filter1d(rng.normal(size=size),rng.uniform(.4,2.0))
        row/=max(row.std(),1e-8);signal+=rng.uniform(.3,3)*row[:,None]
    if rng.random()<.2:
        yy,xx=np.ogrid[:size,:size];cx,cy=rng.uniform(0,size,2);r=rng.uniform(.05,.25)*size
        signal+=rng.uniform(-12,12)*np.exp(-((xx-cx)**2+(yy-cy)**2)/(2*r*r))
    return np.clip(np.rint(signal), 0, 255).astype(np.uint8)


def generate(geometry_seed, appearance_seed):
    mask = geometry_tracks(512, np.random.default_rng(geometry_seed))
    image = render(mask, np.random.default_rng(appearance_seed))
    return image, mask.astype(np.uint8) * 255


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--count', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=52)
    parser.add_argument('--output', type=Path, default=Path('synthetic_tracks'))
    args = parser.parse_args()
    images = args.output / 'images'
    masks = args.output / 'masks'
    names = [f'tracks_s{args.seed}_g{i:07d}_v00.png' for i in range(args.count)]
    for folder in (images, masks):
        for name in names:
            if (folder / name).exists():
                parser.error(f'Файл уже существует: {folder / name}')

    images.mkdir(parents=True, exist_ok=True)
    masks.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(names):
        geometry_seed = [args.seed, i, 1]
        appearance_seed = [args.seed, i, 2]
        image, mask = generate(geometry_seed, appearance_seed)
        Image.fromarray(image).save(images / name)
        Image.fromarray(mask).save(masks / name)


if __name__ == '__main__':
    main()
