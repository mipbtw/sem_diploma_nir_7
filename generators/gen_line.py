import argparse
import os
import tempfile
import math
import random
import struct
import zlib
import numpy as np
from scipy import ndimage as ndi
from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass
class Line:
    offset: float
    cap_extra: int
    gap_center: float = 0.
    gap_width: int = 0


@dataclass
class Group:
    cx: float
    cy: float
    cosine: float
    sine: float
    width: int
    lines: List[Line]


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


def _make_layout_base(rng, size, count):
    width, width_jitter = 24, 4
    width_scale_min, width_scale_max = 1.3 / 1.5, 3.4
    shadow_width, cap_extra_max = 2., .6
    length = rng.randint(math.ceil(size / 3), math.floor(size * 3 / 5))
    margin, gap = 6, 8
    available = size - 2 * margin - (count - 1) * gap
    for attempt in range(50000):
        specs = []
        for _ in range(count):
            n = rng.randint(1, 6)
            base_group_width = width + rng.randint(-width_jitter, width_jitter)
            minimum=math.ceil(base_group_width*width_scale_min)
            maximum=math.floor(base_group_width*width_scale_max)
            group_width=rng.randint(minimum,maximum)
            max_extra=math.ceil(group_width*cap_extra_max)
            step = group_width + max_extra + 2 * shadow_width + rng.randint(7, 11)
            offsets = [0]
            for _ in range(n - 1):
                offsets.append(offsets[-1] + step + rng.randint(-2, 2))
            shift = offsets[-1] / 2
            offsets = [offset - shift for offset in offsets]
            specs.append((group_width, offsets, offsets[-1] - offsets[0] + group_width + max_extra + 2 * shadow_width))
        total = sum(spec[2] for spec in specs)
        if total <= available:
            break
    else:
        raise RuntimeError('Не удалось разместить группы полос')

    slack_per_group = (available - total) / count
    boxes = []
    shadow_length = length + 20
    for _, _, group_w in specs:
        angle = rng.uniform(-0.3, 0.3)
        for _ in range(100):
            cosine, sine = math.cos(angle), math.sin(angle)
            bbox_w = abs(cosine) * group_w + abs(sine) * shadow_length
            bbox_h = abs(sine) * group_w + abs(cosine) * shadow_length
            if bbox_w <= group_w + slack_per_group and bbox_h <= size - 2 * margin:
                break
            angle *= 0.8
        else:
            cosine, sine, bbox_w, bbox_h = 1.0, 0.0, group_w, shadow_length
        boxes.append((cosine, sine, bbox_w, bbox_h))
    free = max(0.0, size - 2 * margin - (count - 1) * gap - sum(b[2] for b in boxes))
    weights = [rng.random() for _ in range(count + 1)]
    weight_sum = sum(weights)
    spaces = [free * w / weight_sum for w in weights]
    x = margin + spaces[0]
    result = []
    for i, ((group_width, offsets, _), box) in enumerate(zip(specs, boxes)):
        cosine, sine, bbox_w, bbox_h = box
        cx = x + bbox_w / 2
        cy = margin + bbox_h / 2 + rng.random() * (size - 2 * margin - bbox_h)
        extra = 0
        if rng.random() < .5:
            extra = rng.randint(max(1, math.ceil(group_width * .1)), max(1, math.ceil(group_width * .6)))
        stripe_lines = [Line(offset, cap_extra=extra) for offset in offsets]
        result.append(Group(cx, cy, cosine, sine, group_width, stripe_lines))
        x += bbox_w + gap + spaces[i + 1]
    return result, length


def _group_boxes_overlap(a,b,gap=8.):
    ax,ay,ac,asi,aw,ah=a;bx,by,bc,bs,bw,bh=b
    axes=((ac,asi),(-asi,ac),(bc,bs),(-bs,bc))
    for ux,uy in axes:
        distance=abs((bx-ax)*ux+(by-ay)*uy)
        ra=aw/2*abs(ac*ux+asi*uy)+ah/2*abs(-asi*ux+ac*uy)
        rb=bw/2*abs(bc*ux+bs*uy)+bh/2*abs(-bs*ux+bc*uy)
        if distance>=ra+rb+gap:return False
    return True


def make_layout(rng, size):
    count = rng.randint(1, 5)
    margin = 6.
    import copy
    base, length = _make_layout_base(rng, size, count)
    for attempt in range(12):
        result=copy.deepcopy(base)
        placed=[];success=True
        order=sorted(range(len(result)),key=lambda i:len(result[i].lines)*result[i].width,reverse=True)
        for i in order:
            g=result[i]
            gw=g.lines[-1].offset-g.lines[0].offset+g.width+math.ceil(g.width*.6)+4
            gh=length+20
            for trial in range(600):
                angle=math.radians(rng.uniform(0., 360.))
                c,si=math.cos(angle),math.sin(angle)
                bw=abs(c)*gw+abs(si)*gh;bh=abs(si)*gw+abs(c)*gh
                if bw>size-2*margin or bh>size-2*margin:continue
                cx=rng.uniform(margin+bw/2,size-margin-bw/2)
                cy=rng.uniform(margin+bh/2,size-margin-bh/2)
                box=(cx,cy,c,si,gw,gh)
                if any(_group_boxes_overlap(box,p) for p in placed):continue
                g.cx,g.cy,g.cosine,g.sine=cx,cy,c,si
                placed.append(box)
                break
            else:success=False;break
        if success:return result,length
    def box_for(g):
        w=g.lines[-1].offset-g.lines[0].offset+g.width+math.ceil(g.width*.6)+4
        h=length+20
        return (g.cx,g.cy,g.cosine,g.sine,w,h)
    def fits(g,others):
        box=box_for(g);_,_,c,si,w,h=box
        bw=abs(c)*w+abs(si)*h;bh=abs(si)*w+abs(c)*h
        if g.cx-bw/2<margin-1e-8 or g.cx+bw/2>size-margin+1e-8:return False
        if g.cy-bh/2<margin-1e-8 or g.cy+bh/2>size-margin+1e-8:return False
        if any(_group_boxes_overlap(box,box_for(p),gap=2.) for p in others):return False
        return True
    rotations=[0.,90.,180.,270.];rng.shuffle(rotations)
    for rotation in rotations:
        result=copy.deepcopy(base)
        t=math.radians(rotation);ct,st=math.cos(t),math.sin(t)
        for g in result:
            x,y=g.cx-size/2,g.cy-size/2
            g.cx,g.cy=size/2+ct*x-st*y,size/2+st*x+ct*y
            c,si=g.cosine,g.sine
            g.cosine,g.sine=ct*c-st*si,st*c+ct*si
        if not all(fits(g,[p for p in result if p is not g]) for g in result):continue
        for _ in range(3):
            for g in result:
                current=math.atan2(g.sine,g.cosine)
                previous=(g.cx,g.cy,g.cosine,g.sine)
                for trial in range(120):
                    angle=current+math.radians(rng.uniform(-18.,18.))
                    g.cx=previous[0]+rng.uniform(-4,4);g.cy=previous[1]+rng.uniform(-4,4)
                    g.cosine,g.sine=math.cos(angle),math.sin(angle)
                    if fits(g,[p for p in result if p is not g]):break
                    g.cx,g.cy,g.cosine,g.sine=previous
                else:g.cx,g.cy,g.cosine,g.sine=previous
        return result, length
    return base, length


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

def _line_mask_array(u, v, group_width, length, line):
    local_u=u-line.offset
    def distance(vv,w,h):
        r=min(w/2,h/2)
        qx=np.abs(local_u)-(w/2-r);qy=np.abs(vv)-(h/2-r)
        return np.hypot(np.maximum(qx,0),np.maximum(qy,0))+np.minimum(np.maximum(qx,qy),0)-r
    d=distance(v,group_width,length)
    extra = line.cap_extra
    for end in (-1, 1) if extra else ():
        effective = min(length, max(12, group_width + extra))
        center=end*(length/2-effective/2)
        d=np.minimum(d,distance(v-center,group_width+extra,effective))
    result=d<=0
    if line.gap_width:result&=np.abs(v-line.gap_center)>=line.gap_width/2
    return result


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
    size = 512
    settings = RENDER_SETTINGS
    rng = random.Random(seed)
    geometry = np.zeros((size, size), dtype=bool)
    yy, xx = np.ogrid[:size, :size]
    layout, length = make_layout(rng, size)
    for group in layout:
        for line in group.lines:
            if rng.random() < .15:
                line.gap_center = rng.uniform(-length * .35, length * .35)
                line.gap_width = rng.randint(2, 5)
        dx, dy = xx + .5 - group.cx, yy + .5 - group.cy
        u = dx * group.cosine + dy * group.sine
        v = -dx * group.sine + dy * group.cosine
        for line in group.lines:
            geometry |= _line_mask_array(u, v, group.width, length, line)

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
    if args.count < 1:
        parser.error('--count должен быть >= 1')
    if args.seed is not None and args.seed < 0:
        parser.error('--seed должен быть неотрицательным')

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
