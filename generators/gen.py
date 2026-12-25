import argparse
import os
import tempfile
import math
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import gaussian_filter1d
from PIL import Image

def _flat_curve(rng, width, height):
    length = float(rng.uniform(0.25,0.50) * (width - 1))
    left_angle = float(rng.uniform(70, 85))
    right_angle = float(rng.uniform(70, 85))
    baseline = float(rng.uniform(.84, .91) * (height - 1))
    desired_rise = float(baseline - rng.uniform(.19, .29) * (height - 1))
    left_cot = 1/np.tan(np.deg2rad(left_angle))
    right_cot = 1/np.tan(np.deg2rad(right_angle))
    maximum_rise = (width-3-length)/(left_cot + right_cot)
    rise = min(desired_rise, maximum_rise)
    top = baseline - rise
    left_run, right_run = rise * left_cot, rise * right_cot
    min_center = 1 + left_run + length/2
    max_center = width - 2 - right_run - length / 2
    requested_center = (0.5 + rng.uniform(-.12, .12)) * (width - 1)
    center = float(np.clip(requested_center, min_center, max_center))
    left, right = center - length / 2, center + length / 2
    x = np.arange(width,dtype=float)
    curve = np.full(width,top,dtype=float)
    left_side = x<left
    right_side = x>right
    curve[left_side]+=(left - x[left_side])/left_cot
    curve[right_side]+=(x[right_side] - right)/right_cot
    return curve, {'top_length_px': length,'left_angle_deg': left_angle,'right_angle_deg': right_angle,'top_left_x_px': left,'top_right_x_px': right,'center_x_px': center,'top_y_px': top,'rise_px': rise}

def _round_cap(curve, geometry):
    half = geometry['top_length_px'] / 2
    height = min(0.08 * curve.size, half * 0.45,geometry['top_y_px'] -2)
    radius = (half**2+height**2)/(2*height)
    xx = np.arange(curve.size) - geometry['center_x_px']
    selected = np.abs(xx) <= half
    result = curve.copy()
    result[selected] = geometry['top_y_px']-(np.sqrt(np.maximum(0, radius * radius - xx[selected]**2)) - (radius-height))
    return result

def _add_steps(rng, curve, geometry, side):
    rng.random()
    height_scl = geometry['rise_px']
    width_scl = height_scl/np.tan(np.deg2rad(geometry[f'{side}_angle_deg']))
    if width_scl < 4:
        return curve,[]
    cnt = int(rng.integers(1,min(3,int(width_scl//4))+1))
    proc_scl= max(rng.uniform(0.12,0.20),cnt/min(width_scl,height_scl))
    w_step=rng.uniform(0.8,2.5)
    h_step=rng.uniform(0.25,1.0)
    total_length = np.clip(width_scl*proc_scl* w_step,cnt,width_scl*0.65)
    total_height = np.clip(height_scl*proc_scl* h_step,cnt,height_scl*0.5)
    lengths=rng.uniform(0.6,1.4,cnt)
    lengths=1+lengths/lengths.sum()*(total_length-cnt)
    heights=rng.uniform(0.6,1.4,cnt)
    heights=1+heights/heights.sum()*(total_height-cnt)
    gaps=rng.uniform(.6,1.4,cnt+1)
    gaps*=(width_scl-total_length)/gaps.sum()
    slope=(height_scl-total_height)/gaps.sum()
    points_x,points_y=[0.0],[0.0]
    offset, depth=0.0,0.0
    records=[]
    if side == 'left':
        start=geometry['top_left_x_px']
    else:
        start=geometry['top_right_x_px']
    if side == 'left':
        direction = -1 
    else:
        direction = 1 
    for i in range(cnt):
        offset+=gaps[i]
        depth+=gaps[i]*slope
        points_x.append(offset)
        points_y.append(depth)
        records.append((lengths[i],start+direction*offset,start+direction*(offset+lengths[i])))
        offset+=float(lengths[i])
        points_x.extend([offset, offset])
        points_y.extend([depth, depth + float(heights[i])])
        depth += float(heights[i])
    points_x.append(width_scl)
    points_y.append(height_scl)
    x=np.arange(curve.size, dtype=float)
    distance=direction*(x - start)
    selected=(distance>0)&(distance < width_scl)
    curve=curve.copy()
    curve[selected] = geometry['top_y_px'] + np.interp(distance[selected], points_x, points_y)
    return curve, records

def _shape_details(rng, curve, geometry):
    rng.random()
    records=[]
    if rng.random() <0.85:
        sides=('left', 'right')
    else: 
        sides=(str(rng.choice(['left', 'right'])),)
    for side in sides:
        curve, steps = _add_steps(rng, curve, geometry, side)
        records.extend(steps)
    xx=np.arange(curve.size)
    points=[]
    for side in ('left', 'right'):
        if side == 'left':
            direction = -1
        else:
            direction = 1
        top=geometry[f'top_{side}_x_px']
        run=geometry['rise_px']/np.tan(np.deg2rad(geometry[f'{side}_angle_deg']))
        for position in (top,top+direction*run):
            if rng.random()<0.5:
                radius = min(2.0,geometry['top_length_px']/12,run/8)
                points.append((position,max(0.25, radius)))
    for length,start,end in records:
        radius = max(0.25,min(1,length/4))
        for position in (start,end):
            if rng.random()<0.5:
                points.append((position, radius))
    source = curve.copy()
    smoothing_cache={}
    for position, radius in points:
        if radius not in smoothing_cache:
            smoothing_cache[radius]=gaussian_filter1d(source,sigma=radius,mode='nearest',truncate=3)
        smoothed=smoothing_cache[radius]
        zone=np.abs(xx-position)<=3*radius
        curve[zone]=smoothed[zone]
    return curve


def build_geometry(rng):
    width = height = 512
    curve, geometry = _flat_curve(rng, width, height)
    if rng.random() < .5:
        curve = _round_cap(curve, geometry)
    curve = _shape_details(rng, curve, geometry)
    return np.arange(height)[:, None] >= curve[None, :]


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
    data[anchors] = 1
    data[holes] = 0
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
    'mask_radius': 2.0,
    'mask_sigma': 1.1,
    'mask_miss_cost': 3.0,
    'mask_smoothness': 0.12,
    'material_level': 175.0,
    'material_frame_jitter': 45.0,
    'material_texture': 30.0,
    'background_frame_jitter': 20.0,
    'background_texture': 18.0,
    'field_scale': 24.0,
    'mask_roughness': 2.0,
    'mask_roughness_correlation': 2.5,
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


def atomic_write(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.'+path.name+'.',suffix='.tmp',delete=False) as stream:
            temporary=Path(stream.name);stream.write(data)
        os.replace(temporary,path)
    finally:
        if temporary is not None:temporary.unlink(missing_ok=True)


def generate(seed):
    settings = RENDER_SETTINGS
    region = build_geometry(np.random.default_rng(seed))
    material = apply_body_damage(region, settings, seed)
    smooth_mask = refine_mask_labels(
        material, region, settings['mask_radius'], settings['mask_sigma'],
        settings['mask_miss_cost'], settings['mask_smoothness'],
    )
    surface = roughen_binary_contour(
        smooth_mask, region & ~material, settings['mask_roughness'],
        settings['mask_roughness_correlation'], seed,
    )
    signed = ndi.distance_transform_edt(surface) - ndi.distance_transform_edt(~surface)
    signed -= np.sign(signed) * .5
    image = render_intensity_fields(surface, signed, settings, seed)
    return image, surface.astype(np.uint8) * 255


def save_array(path,array):
    import io
    stream=io.BytesIO();Image.fromarray(array).save(stream,format='PNG')
    atomic_write(path,stream.getvalue())


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--count',type=int,default=6)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--out',type=Path,default=Path('generated_sem'))
    args=p.parse_args()
    out=args.out.expanduser().absolute();requested=out;i=0
    while out.exists():i+=1;out=requested.with_name(requested.name+f'_{i:03d}')
    for i in range(args.count):
        seed=args.seed+i
        try:
            image, mask = generate(seed)
            name = f'{i:04d}.png'
            save_array(out / 'images' / name, image)
            save_array(out / 'masks' / name, mask)
        except OSError as error:
            p.exit(1, f'Ошибка при обработке кадра {i + 1}: {error}\n')


if __name__=='__main__':main()