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

def geometry_litho(size,rng):
    mask=np.zeros((size,size),bool);yy,xx=np.ogrid[:size,:size];scale=size/512
    count=int(rng.integers(1,9));groups=int(rng.integers(1,min(3,count)+1));remaining=count
    for g in range(groups):
        n=remaining if g==groups-1 else int(rng.integers(1,remaining-(groups-g-1)+1));remaining-=n
        length=rng.uniform(.16,.60)*size;width=rng.uniform(7,30)*scale
        spacing=width+rng.uniform(14,70)*scale
        angle=rng.choice([0,math.pi/2]) + rng.normal(0,.025) if rng.random()<.8 else rng.uniform(0,math.pi)
        cx,cy=rng.uniform(.18,.82,2)*size
        across=(-(xx-cx)*math.sin(angle)+(yy-cy)*math.cos(angle))
        along=(xx-cx)*math.cos(angle)+(yy-cy)*math.sin(angle)
        for j in range(n):
            offset=(j-(n-1)/2)*spacing
            w=width*rng.uniform(.8,1.2);L=length*rng.uniform(.85,1.15)
            r=w/2;cap=np.clip(np.abs(along)-(L/2-r),0,None)
            xprofile=_field(rng,(1,size),max(2,9*scale))[0]
            jitter=ndi.map_coordinates(xprofile[None,:],[np.zeros_like(np.broadcast_to(along,(size,size))),np.clip(along+size/2,0,size-1)],order=1,mode='nearest')
            local=(across-offset-jitter*.4*scale)**2+cap**2<=r*r
            mask|=local
    mask=_rough(mask,rng,rng.uniform(.2,1.2)*scale,max(.6,2.5*scale))
    return mask


def render(mask, rng):
    size = mask.shape[0]
    shape = mask.shape
    background = rng.uniform(14, 60)
    body = rng.uniform(max(background + 55, 150), 235)
    sigma = rng.uniform(.45, 1.35)
    noise_bg = rng.uniform(3, 13)
    noise_body = rng.uniform(5, 24)
    edge_sigma = rng.uniform(.55, 1.9)
    rim = rng.uniform(35, 145) if rng.random() < .7 else rng.uniform(0, 35)
    if rng.random() < .35:
        body = background + rng.uniform(25, 70)
    texture_sigma = rng.uniform(.35, .8)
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
    mask = geometry_litho(512, np.random.default_rng(geometry_seed))
    image = render(mask, np.random.default_rng(appearance_seed))
    return image, mask.astype(np.uint8) * 255


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--count', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=52)
    parser.add_argument('--output', type=Path, default=Path('synthetic_litho'))
    args = parser.parse_args()
    if args.count < 1:
        parser.error('--count должен быть не меньше 1')
    if args.seed < 0:
        parser.error('--seed должен быть неотрицательным')

    images = args.output / 'images'
    masks = args.output / 'masks'
    names = [f'litho_s{args.seed}_g{i:07d}_v00.png' for i in range(args.count)]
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
