import argparse
import os
import tempfile
import math
import random
import struct
import zlib
import numpy as np
from scipy import ndimage as ndi
from pathlib import Path
KINDS = ('stripe', 'capsule', 'expanded', 'wedge', 'hourglass', 'circle', 'ellipse', 'triangle', 'polygon', 'L', 'T', 'X', 'polyline')
def object_mask(size, spec):
    from PIL import Image, ImageDraw
    canvas = Image.new('L', (size, size))
    d = ImageDraw.Draw(canvas)
    w, h = spec['width'], spec['length']
    a = math.radians(spec['angle'])
    c, s = math.cos(a), math.sin(a)
    def point(p):
        x, y = p
        return (spec['cx'] + x*c - y*s, spec['cy'] + x*s + y*c)
    def polygon(points):
        d.polygon([point(p) for p in points], fill=255)
    def segment(p, q, thickness, rounded=True):
        p, q = point(p), point(q)
        d.line([p, q], fill=255, width=max(1, round(thickness)))
        if rounded:
            r = thickness/2
            for x,y in (p,q):
                d.ellipse((x-r,y-r,x+r,y+r), fill=255)
    k = spec['kind']
    if k in ('stripe','expanded'):
        polygon([(-h/2,-w/2),(h/2,-w/2),(h/2,w/2),(-h/2,w/2)])
        if k == 'expanded':
            for end, extra in ((-1,spec['start_extra']),(1,spec['end_extra'])):
                x = end*h/2
                x2 = x-end*min(h/3,w)
                polygon([(x,-w/2-extra),(x2,-w/2-extra),(x2,w/2+extra),(x,w/2+extra)])
    elif k == 'capsule':
        segment((-max(0,h-w)/2,0),(max(0,h-w)/2,0),w)
    elif k in ('circle','ellipse'):
        rx, ry = (w/2,w/2) if k == 'circle' else (h/2,w/2)
        polygon([(rx*math.cos(t*math.tau/120),ry*math.sin(t*math.tau/120)) for t in range(120)])
    elif k == 'wedge':
        polygon([(-h/2,-w/2),(h/2,-w*.1),(h/2,w*.1),(-h/2,w/2)])
    elif k == 'hourglass':
        polygon([(-h/2,-w/2),(0,-w*.15),(h/2,-w/2),(h/2,w/2),(0,w*.15),(-h/2,w/2)])
    elif k in ('triangle','polygon'):
        n = 3 if k == 'triangle' else spec['sides']
        polygon([(h/2*math.cos(i*math.tau/n),w/2*math.sin(i*math.tau/n)) for i in range(n)])
    else:
        paths = {'L': [[(-h/2,-h/3),(-h/2,h/3),(h/2,h/3)]],
                 'T': [[(-h/2,-h/3),(h/2,-h/3)],[(0,-h/3),(0,h/3)]],
                 'X': [[(-h/2,-h/3),(h/2,h/3)],[(-h/2,h/3),(h/2,-h/3)]],
                 'polyline': [[(-h/2,0),(-h/6,-h/3),(h/6,h/3),(h/2,0)]]}
        for path in paths[k]:
            for p,q in zip(path,path[1:]):
                segment(p,q,w)
    return canvas

DEFECT_KINDS = ('charging', 'contamination', 'scan_dropout', 'scan_interference', 'defocus', 'astigmatism')
FREE_KINDS = KINDS + ('rectangle','ring','star','blob','arc')
def _free_primitive(size,spec):
    if spec['kind'] in KINDS:return np.asarray(object_mask(size,spec))>0
    from PIL import Image,ImageDraw
    canvas=Image.new('L',(size,size));draw=ImageDraw.Draw(canvas)
    angle=math.radians(spec['angle']);c,s=math.cos(angle),math.sin(angle)
    def points(vertices):
        return [(spec['cx']+x*c-y*s,spec['cy']+x*s+y*c) for x,y in vertices]
    rx,ry=spec['length']/2,spec['width']/2
    kind=spec['kind']
    if kind=='rectangle':vertices=[(-rx,-ry),(rx,-ry),(rx,ry),(-rx,ry)]
    elif kind=='star':
        count=spec['star_points'];vertices=[]
        for i in range(2*count):
            t=i*math.pi/count;r=1. if i%2==0 else spec['inner_ratio']
            vertices.append((r*rx*math.cos(t),r*ry*math.sin(t)))
    elif kind=='blob':
        vertices=[]
        for i in range(96):
            t=i*math.tau/96
            r=1+.18*math.sin(3*t+spec['phase1'])+.10*math.sin(5*t+spec['phase2'])
            vertices.append((rx*r*math.cos(t),ry*r*math.sin(t)))
    elif kind=='ring':
        vertices=[(rx*math.cos(i*math.tau/120),ry*math.sin(i*math.tau/120)) for i in range(120)]
        draw.polygon(points(vertices),fill=255)
        ratio=spec['inner_ratio']
        draw.polygon(points([(x*ratio,y*ratio) for x,y in vertices]),fill=0)
        return np.asarray(canvas)>0
    elif kind=='arc':
        start=spec['arc_start'];span=spec['arc_span']
        vertices=[(rx*math.cos(start+i*span/100),ry*math.sin(start+i*span/100)) for i in range(101)]
        draw.line(points(vertices),fill=255,width=max(2,round(min(rx,ry)*spec['stroke_ratio'])),joint='curve')
        return np.asarray(canvas)>0
    draw.polygon(points(vertices),fill=255)
    return np.asarray(canvas)>0

def _integer_translate(mask,dx,dy):
    h,w=mask.shape;dx=int(dx);dy=int(dy);out=np.zeros_like(mask)
    x0=max(0,dx);x1=min(w,w+dx);y0=max(0,dy);y1=min(h,h+dy)
    if x1>x0 and y1>y0:out[y0:y1,x0:x1]=mask[y0-dy:y1-dy,x0-dx:x1-dx]
    return out

def _free_position(mask,rng,size,allow_crop):
    yy,xx=np.nonzero(mask)
    if allow_crop:
        dx=rng.randint(-size//2,size//2);dy=rng.randint(-size//2,size//2)
    else:
        dx=rng.randint(-int(xx.min())+2,size-3-int(xx.max()))
        dy=rng.randint(-int(yy.min())+2,size-3-int(yy.max()))
    return _integer_translate(mask, dx, dy)

def _contact_placement(mask,body,rng,mode):
    size=mask.shape[0];by,bx=np.nonzero(body);my,mx=np.nonzero(mask)
    anchor=rng.randrange(len(bx));own=rng.randrange(len(mx))
    ax=int(bx[anchor])-int(mx[own]);ay=int(by[anchor])-int(my[own])
    theta=rng.uniform(0,math.tau);ux,uy=math.cos(theta),math.sin(theta)
    def at(t):
        dx=ax+round(ux*t);dy=ay+round(uy*t)
        return _integer_translate(mask, dx, dy)
    stride=max(2,size//32);previous=2*size
    first=None
    for distance in range(2*size,-1,-stride):
        candidate=at(distance)
        if np.any(candidate&body):
            for fine in range(previous,distance-1,-1):
                c=at(fine)
                if np.any(c&body):first=fine;break
            break
        previous=distance
    if first is None:
        candidate=at(0)
        if not np.any(candidate & body):
            return None
        for fine in range(previous,-1,-1):
            c=at(fine)
            if np.any(c&body):first=fine;break
    if mode=='overlap':
        desired=rng.uniform(.05,.75);best=None;score=float('inf')
        for t in range(first,-1,-max(1,size//128)):
            c=at(t)
            frac=float((c&body).sum()/max(1,c.sum()))
            if abs(frac-desired)<score:score=abs(frac-desired);best=c
            if frac>=desired:break
        if best is None:best=at(first)
        return best
    touching=at(first+1)
    if not touching.any() or np.any(touching&body) or not np.any(touching&ndi.binary_dilation(body,structure=np.ones((3,3)))):
        return None
    if mode=='touch':return touching
    gap=rng.randint(3,18)
    for extra in range(gap,gap+2*size):
        c=at(first+1+extra)
        if c.any() and not np.any(c&body):
            distances=ndi.distance_transform_edt(~body)
            minimum=float(distances[c].min())
            if minimum>=2:return c
    return None

def make_free_geometry(rng, size):
    body = np.zeros((size, size), dtype=bool)
    for _ in range(6):
        width=rng.uniform(size*.025,size*.22);length=rng.uniform(size*.06,size*.48)
        spec=dict(kind=rng.choice(FREE_KINDS),cx=size/2,cy=size/2,width=width,length=length,
            angle=rng.uniform(0,360),start_extra=rng.uniform(0,width*.6),end_extra=rng.uniform(0,width*.6),
            sides=rng.randint(4,10),star_points=rng.randint(5,9),inner_ratio=rng.uniform(.35,.75),
            phase1=rng.uniform(0,math.tau),phase2=rng.uniform(0,math.tau),
            arc_start=rng.uniform(0,math.tau),arc_span=rng.uniform(math.pi*.5,math.pi*1.8),stroke_ratio=rng.uniform(.15,.5))
        base=_free_primitive(size,spec)
        actual = rng.choice(('free', 'separate', 'near', 'touch', 'overlap', 'bridge')) if body.any() else 'free'
        if actual in ('touch', 'overlap', 'near', 'bridge'):
            for _ in range(16):
                candidate = _contact_placement(base, body, rng, actual)
                if candidate is not None:
                    local = candidate
                    break
            else:
                actual = 'free'
        if actual in ('free', 'separate'):
            clearance = rng.randint(2, 12)
            dist = ndi.distance_transform_edt(~body) if body.any() else None
            for _ in range(200):
                local = _free_position(base, rng, size, rng.random() < .2)
                if not local.any():
                    continue
                if actual == 'free' or dist is None or float(dist[local].min()) > clearance:
                    break
            else:
                local = _free_position(base, rng, size, True)
        if actual=='bridge':
            from PIL import Image,ImageDraw
            distance,nearest=ndi.distance_transform_edt(~body,return_indices=True)
            yy,xx=np.nonzero(local);j=int(np.argmin(distance[yy,xx]));y,x=int(yy[j]),int(xx[j])
            target=(int(nearest[1,y,x]),int(nearest[0,y,x]));thick=rng.randint(1, 12)
            bridge=Image.new('L',(size,size));ImageDraw.Draw(bridge).line([(x,y),target],fill=255,width=thick)
            local|=np.asarray(bridge)>0
        body |= local
    return body

def binary_potts_cut(q, smoothness=.12, capacity_scale=1000000, miss_cost=1.):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import maximum_flow,breadth_first_order
    eps=1e-9
    variable=(q>eps)&(q<1-eps)
    fixed=q>=1-eps
    ids=np.full(q.shape,-1,dtype=np.int64);n=int(variable.sum())
    ids[variable]=np.arange(n)
    source,sink=n,n+1
    p=np.clip(q[variable],eps,1-eps)
    d0=miss_cost*p;d1=1-p
    rr=[];cc=[];vv=[]
    for axis in (0,1):
        left=(slice(None,-1),slice(None)) if axis==0 else (slice(None),slice(None,-1))
        right=(slice(1,None),slice(None)) if axis==0 else (slice(None),slice(1,None))
        a,b=ids[left],ids[right]
        fa,fb=fixed[left],fixed[right]
        pairs=(a>=0)&(b>=0)
        aa,bb=a[pairs],b[pairs]
        w=np.full(aa.size,round(smoothness*capacity_scale),dtype=np.int64)
        rr.extend([aa,bb]);cc.extend([bb,aa]);vv.extend([w,w])
        for i,j,f in ((a,b,fb),(b,a,fa)):
            selected=(i>=0)&(j<0)
            np.add.at(d0,i[selected&f],smoothness)
            np.add.at(d1,i[selected&~f],smoothness)
    node=np.arange(n,dtype=np.int64)
    rr.extend([np.full(n,source),node]);cc.extend([node,np.full(n,sink)])
    vv.extend([np.rint(d0*capacity_scale).astype(np.int64),np.rint(d1*capacity_scale).astype(np.int64)])
    labels = fixed.copy()
    if n:
        graph=coo_matrix((np.concatenate(vv),(np.concatenate(rr),np.concatenate(cc))),shape=(n+2,n+2),dtype=np.int64).tocsr()
        graph.eliminate_zeros()
        result=maximum_flow(graph,source,sink,method='dinic')
        residual=graph-result.flow;residual.eliminate_zeros()
        residual.data=(residual.data>0).astype(np.int64);residual.eliminate_zeros()
        reachable=breadth_first_order(residual,source,directed=True,return_predecessors=False)
        foreground=np.zeros(n+2,dtype=bool);foreground[reachable]=True
        labels[variable]=foreground[:n]
    return labels

def refine_mask_labels(material, geometry, radius, sigma, miss_cost, smoothness):
    holes = geometry & ~material
    inside = ndi.distance_transform_edt(material) - .5
    outside = ndi.distance_transform_edt(~material) - .5
    signed = np.where(material, inside, -outside)
    band = (np.abs(signed) <= radius) & ~holes
    q = ndi.gaussian_filter(material.astype(float), sigma, mode='nearest')
    anchors = material & (inside >= ndi.maximum_filter(inside, size=3))
    data = np.where(band, q, material.astype(float))
    data[anchors] = 1.
    data[holes] = 0.
    return binary_potts_cut(data, smoothness, miss_cost=miss_cost)

def gray_boundary_transition(surface, signed, half, amplitude, seed):
    delta=np.zeros(signed.shape,float)
    contour=ndi.maximum_filter(surface,size=3)!=ndi.minimum_filter(surface,size=3)
    if contour.any():
        rng=np.random.default_rng([seed, 1])
        field=ndi.gaussian_filter(rng.normal(size=signed.shape),.8,mode='reflect')
        field/=max(float(field.std()),1e-12)
        displacement=amplitude*np.tanh(field)
        _,nearest=ndi.distance_transform_edt(~contour,return_indices=True)
        delta=displacement[tuple(nearest)]
    outer_half=np.maximum(.25,half+delta)
    distance=np.where(signed<0,signed*half/outer_half,signed)
    transition=np.clip((distance+half)/max(2*half,1e-12),0,1)
    return transition,outer_half

def apply_local_intensity_patch(signal,surface,options,seed,kind,salt,cache=None):
    rng=np.random.default_rng([seed, salt])
    probability=options[kind+'_probability']
    selected=bool(rng.random()<probability)
    if not selected or not surface.any():return signal
    if cache is None:cache={}
    if 'points' not in cache:cache['points']=np.argwhere(surface)
    points=cache['points'];cy,cx=map(int,points[int(rng.integers(len(points)))])
    diameter=float(rng.uniform(options[kind+'_diameter_min'],options[kind+'_diameter_max']))
    intensity=float(rng.uniform(options[kind+'_intensity_min'],options[kind+'_intensity_max']))
    sigma=diameter/(2*math.sqrt(2*math.log(2)))
    yy,xx=np.ogrid[:surface.shape[0],:surface.shape[1]]
    weight=(intensity/100)*np.exp(-((xx-cx)**2+(yy-cy)**2)/(2*sigma*sigma))
    target=255. if kind=='bloom' else 0.
    signal=signal*(1-weight)+target*weight
    return signal

def render_intensity_fields(surface,signed,o,seed):
    rng=np.random.default_rng([seed, 2])
    shape=surface.shape
    def field(scale):
        f=ndi.gaussian_filter(rng.normal(size=shape),scale,mode='reflect')
        f-=f.mean();f/=max(float(f.std()),1e-12)
        return 1.5*np.tanh(f/1.5)
    background_mean=float(np.clip(o['background']+rng.uniform(-o['background_frame_jitter'],o['background_frame_jitter']),0,255))
    material_mean=float(np.clip(o['material_level']+rng.uniform(-o['material_frame_jitter'],o['material_frame_jitter']),0,255))
    background=background_mean+o['background_texture']*field(o['field_scale'])
    material=material_mean+o['material_texture']*field(o['field_scale'])
    material-=rng.uniform(0,o['stripe_grain'],shape)
    background=np.clip(background,0,255);material=np.clip(material,0,255)
    realism_rng=np.random.default_rng([seed, 3])
    width_factor=float(realism_rng.uniform(1-o['width_variation'],1+o['width_variation']))
    realism_rng.random(2)
    background = o['grain_level'] + .15 * (background - background_mean)
    material = background + o['grain_body_contrast'] + .05 * (material - material_mean)
    half = o['edge_width'] * width_factor / 2
    half *= o['grain_boundary_scale']
    local_width = np.ones(shape)
    local = ndi.gaussian_filter(realism_rng.normal(size=shape), 4., mode='reflect')
    local /= max(float(local.std()), 1e-12)
    local_width += o['width_variation'] * np.tanh(local)
    local_width *= o['grain_outer_scale']
    transition_signed = np.where(signed < 0, signed / local_width, signed)
    transition, outer_half = gray_boundary_transition(surface, transition_signed, half, o['gray_roughness'], seed)
    outer_half *= local_width
    signal = background + (material - background) * transition
    patch_cache={}
    signal=apply_local_intensity_patch(signal,surface,o,seed,'bloom',4,cache=patch_cache)
    signal=apply_local_intensity_patch(signal,surface,o,seed,'darkening',5,cache=patch_cache)
    white = realism_rng.normal(size=shape)
    grain = ndi.gaussian_filter(realism_rng.normal(size=shape), .8, mode='reflect')
    grain /= max(float(grain.std()), 1e-12)
    signal += o['fine_texture'] * np.clip(.5 * white + math.sqrt(.75) * grain, -3, 3)
    shadow = (~surface) & (-signed > outer_half) & (-signed <= outer_half + o['shadow_width'])
    if shadow.any():
        depth = outer_half + o['shadow_width'] + signed
        blend = np.clip(depth / o['shadow_fade_width'], 0, 1)
        blend = np.floor(blend * (o['edge_levels'] - 1) + .5) / (o['edge_levels'] - 1)
        signal[shadow] = background[shadow] + (o['shadow_level'] - background[shadow]) * blend[shadow] * .15
    signal = ndi.gaussian_filter(signal, o['psf_sigma'], mode='reflect')
    noise_rng=np.random.default_rng([seed, 6])
    registration=noise_rng.uniform(-o['noise'],o['noise'],shape)
    grain_rng = np.random.default_rng([seed, 7])
    white = grain_rng.normal(size=shape)
    correlated = ndi.gaussian_filter(grain_rng.normal(size=shape), .45, mode='reflect')
    correlated /= max(float(correlated.std()), 1e-12)
    correlated = ndi.gaussian_filter(correlated, .35, mode='reflect')
    correlated /= max(float(correlated.std()), 1e-12)
    inside = ndi.gaussian_filter(surface.astype(float), o['grain_boundary_softness'], mode='nearest')
    std = o['grain_noise_std'] * (1 - inside) + o['grain_body_noise_std'] * inside
    registration = registration * (1 - .9 * inside) + std * (.35 * white + math.sqrt(1 - .35**2) * correlated)
    scratch_rng=np.random.default_rng([seed, 8])
    scratch_selected=bool(scratch_rng.random()<o['frame_scratch_probability'])
    if scratch_selected:
        angle=float(scratch_rng.uniform(0,np.pi))
        height,width=shape
        cx=float(scratch_rng.uniform(.1,.9)*(width-1));cy=float(scratch_rng.uniform(.1,.9)*(height-1))
        yy,xx=np.ogrid[:height,:width]
        distance=np.abs(-(xx-cx)*np.sin(angle)+(yy-cy)*np.cos(angle))
        alpha=o['frame_scratch_opacity']*np.clip(o['frame_scratch_width']/2+.5-distance,0,1)
        signal=signal*(1-alpha)+o['frame_scratch_level']*alpha
    return np.clip(np.rint(signal + registration), 0, 255).astype(np.uint8)

RENDER_SETTINGS = {
    'noise': 20,
    'background': 25,
    'stripe_grain': 5,
    'edge_width': 10.8,
    'edge_levels': 6,
    'shadow_width': 2.0,
    'shadow_level': 12,
    'shadow_fade_width': 6.0,
    'material_level': 175.0,
    'material_frame_jitter': 45.0,
    'material_texture': 30.0,
    'background_frame_jitter': 20.0,
    'background_texture': 18.0,
    'field_scale': 24.0,
    'gray_roughness': 2.0,
    'width_variation': 0.2,
    'psf_sigma': 0.5,
    'fine_texture': 3.0,
    'bloom_probability': 0.25,
    'scratch_probability': 0.25,
    'chip_probability': 0.35,
    'chip_count': 3,
    'scratch_count': 3,
    'darkening_probability': 0.25,
    'bloom_diameter_min': 10.0,
    'bloom_diameter_max': 50.0,
    'bloom_intensity_min': 70.0,
    'bloom_intensity_max': 90.0,
    'darkening_diameter_min': 10.0,
    'darkening_diameter_max': 50.0,
    'darkening_intensity_min': 70.0,
    'darkening_intensity_max': 90.0,
    'frame_scratch_probability': 0.2,
    'frame_scratch_width': 2.0,
    'frame_scratch_level': 0,
    'frame_scratch_opacity': 0.8,
    'grain_level': 55.0,
    'grain_body_contrast': 42.0,
    'grain_noise_std': 55.0,
    'grain_body_noise_std': 20.0,
    'grain_boundary_softness': 3.0,
    'grain_boundary_scale': 1.3,
    'grain_outer_scale': 1.8,
}

def roughen_binary_contour(mask,protected_holes,amplitude,correlation,seed):
    if not mask.any() or mask.all():
        return mask.copy()
    inside=ndi.distance_transform_edt(mask)-.5
    outside=ndi.distance_transform_edt(~mask)-.5
    signed=np.where(mask,inside,-outside)
    boundary=ndi.maximum_filter(mask,size=3)!=ndi.minimum_filter(mask,size=3)
    rng=np.random.default_rng([seed, 9])
    field=ndi.gaussian_filter(rng.normal(size=mask.shape),correlation,mode='reflect')
    values=field[boundary];field-=float(values.mean())
    field/=max(float(values.std()),1e-12)
    displacement=amplitude*np.tanh(1.2*field)
    _,nearest=ndi.distance_transform_edt(~boundary,return_indices=True)
    displacement=displacement[tuple(nearest)]
    result=(signed+displacement)>=0
    anchors=mask&(inside>=ndi.maximum_filter(inside,size=3))
    result[anchors]=True;result[protected_holes]=False
    labels,count=ndi.label(result,structure=np.ones((3,3),np.uint8))
    touching=np.unique(labels[result&mask]);keep=np.zeros(count+1,bool);keep[touching]=True;keep[0]=False
    result&=keep[labels]
    return result

def apply_body_damage(body,o,seed):
    result=body.copy()
    height,width=body.shape
    for kind,probability,maximum,salt in (
        ('scratches',o['scratch_probability'],o['scratch_count'],10),
        ('chips',o['chip_probability'],o['chip_count'],11)):
        rng=np.random.default_rng([seed, salt])
        selected=bool(rng.random()<probability)
        if selected:
            for _ in range(int(rng.integers(1,maximum+1))):
                candidates=result if kind=='scratches' else result&~ndi.binary_erosion(result)
                points=np.argwhere(candidates)
                if not len(points):break
                cy,cx=map(int,points[int(rng.integers(len(points)))])
                if kind=='chips':
                    radius=float(rng.uniform(1.2,3.2))
                    x0=max(0,math.floor(cx-radius));x1=min(width,math.ceil(cx+radius)+1)
                    y0=max(0,math.floor(cy-radius));y1=min(height,math.ceil(cy+radius)+1)
                    yy,xx=np.ogrid[y0:y1,x0:x1]
                    defect=(xx-cx)**2+(yy-cy)**2<=radius**2
                else:
                    angle=float(rng.uniform(0,2*np.pi));run=float(rng.uniform(12,max(13,body.shape[0]/5)))
                    thickness=float(rng.uniform(1,2))
                    c,si=np.cos(angle),np.sin(angle)
                    rx=abs(c)*run/2+abs(si)*thickness/2
                    ry=abs(si)*run/2+abs(c)*thickness/2
                    x0=max(0,math.floor(cx-rx));x1=min(width,math.ceil(cx+rx)+1)
                    y0=max(0,math.floor(cy-ry));y1=min(height,math.ceil(cy+ry)+1)
                    yy,xx=np.ogrid[y0:y1,x0:x1]
                    u=(xx-cx)*c+(yy-cy)*si
                    v=-(xx-cx)*si+(yy-cy)*c
                    defect=(np.abs(u)<=run/2)&(np.abs(v)<=thickness/2)
                region=result[y0:y1,x0:x1]
                region[defect] = False
    return result

def generate(seed):
    geometry = make_free_geometry(random.Random(seed), 512)
    settings = RENDER_SETTINGS
    material = apply_body_damage(geometry, settings, seed)
    mask = refine_mask_labels(material, geometry, 2., 1.1, 3., .12)
    surface = roughen_binary_contour(mask, geometry & ~material, 2., 2.5, seed)
    signed = ndi.distance_transform_edt(surface) - ndi.distance_transform_edt(~surface)
    signed -= np.sign(signed) * .5
    image = render_intensity_fields(surface, signed, settings, seed)
    return image.tobytes(), (surface.astype(np.uint8) * 255).tobytes()

def atomic_write(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.'+path.name+'.',suffix='.tmp',delete=False) as stream:
            temporary=Path(stream.name);stream.write(data)
        os.replace(temporary,path)
    finally:
        if temporary is not None:temporary.unlink(missing_ok=True)

def save_png(path, pixels, size):
    def chunk(kind, payload):
        return (struct.pack('>I', len(payload)) + kind + payload
                + struct.pack('>I', zlib.crc32(kind + payload)))

    scanlines = b''.join(b'\x00' + pixels[y * size:(y + 1) * size]
                         for y in range(size))
    data = (b'\x89PNG\r\n\x1a\n'
            + chunk(b'IHDR', struct.pack('>IIBBBBB', size, size, 8, 0, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(scanlines)) + chunk(b'IEND', b''))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path,data)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--count', type=int, default=1)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--output', type=Path, default=Path('generated'))
    args = parser.parse_args()
    first_seed = args.seed if args.seed is not None else random.SystemRandom().randrange(2**32)
    for index in range(args.count):
        seed = first_seed + index
        name = f'stripes_{index + 1:04d}_seed_{seed}.png'
        for folder in ('images', 'masks'):
            target = args.output / folder / name
            if target.exists():
                parser.error(f'Файл уже существует: {target}')
    for index in range(args.count):
        seed = first_seed + index
        name = f'stripes_{index + 1:04d}_seed_{seed}.png'
        image, mask = generate(seed)
        save_png(args.output / 'images' / name, image, 512)
        save_png(args.output / 'masks' / name, mask, 512)

if __name__ == '__main__':
    main()
