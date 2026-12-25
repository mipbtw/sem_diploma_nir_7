import argparse
import math
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from PIL import Image, ImageDraw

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

def geometry_particles(size,rng):
    scale=size/512;canvas=Image.new('L',(size,size));draw=ImageDraw.Draw(canvas)
    count=int(rng.integers(30,160));centers=[]
    for _ in range(count):
        radius=float(np.exp(rng.uniform(np.log(2.2*scale),np.log(17*scale))))
        if centers and rng.random()<.25:
            px,py,pr=centers[int(rng.integers(len(centers)))];angle=rng.uniform(0,2*math.pi)
            d=(pr+radius)*rng.uniform(.55,1.15);cx=px+d*math.cos(angle);cy=py+d*math.sin(angle)
        else:cx,cy=rng.uniform(-.025,1.025,2)*size
        ratio=rng.uniform(.65,1.4);angle=rng.uniform(0,2*math.pi);phase=rng.uniform(0,2*math.pi)
        lobes=int(rng.integers(3,8));rough=rng.uniform(.03,.17);vertices=[]
        for t in np.linspace(0,2*math.pi,64,endpoint=False):
            r=radius*(1+rough*math.sin(lobes*t+phase))
            x=r*ratio*math.cos(t);y=r/ratio*math.sin(t)
            vertices.append((cx+x*math.cos(angle)-y*math.sin(angle),cy+x*math.sin(angle)+y*math.cos(angle)))
        draw.polygon(vertices,fill=255);centers.append((cx,cy,radius))
    mask=np.array(canvas)>0
    mask=_rough(mask,rng,rng.uniform(.0,.65)*scale,max(.4,scale))
    return mask


def render(mask, rng):
    size = mask.shape[0]
    shape = mask.shape
    background = rng.uniform(20, 85)
    body = rng.uniform(max(130, background + 60), 235)
    sigma = rng.uniform(.25, .95)
    edge_sigma = rng.uniform(.5, 1.5)
    noise_bg = rng.uniform(15, 62)
    noise_body = rng.uniform(15, 55)
    rim = rng.uniform(0, 38) if rng.random() < .35 else 0.
    texture_sigma = rng.uniform(.25, .75)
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
    mask = geometry_particles(512, np.random.default_rng(geometry_seed))
    image = render(mask, np.random.default_rng(appearance_seed))
    return image, mask.astype(np.uint8) * 255


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--count', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=52)
    parser.add_argument('--output', type=Path, default=Path('synthetic_particles'))
    args = parser.parse_args()
    if args.count < 1:
        parser.error('--count должен быть не меньше 1')
    if args.seed < 0:
        parser.error('--seed должен быть неотрицательным')

    images = args.output / 'images'
    masks = args.output / 'masks'
    names = [f'particles_s{args.seed}_g{i:07d}_v00.png' for i in range(args.count)]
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
