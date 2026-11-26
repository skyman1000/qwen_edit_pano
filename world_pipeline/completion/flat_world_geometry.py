"""Object attributes only: no hosts, dependency edges, floors or architecture."""
import itertools
import math

from .scene_completion import view_check


def number(v):return type(v) in (int,float) and math.isfinite(v)


def size_answer(v):
    if not isinstance(v,dict):raise ValueError('Return size_m: [width,height,depth]')
    choices=[v[k] for k in ('size_m','full_size_m') if k in v]
    if not choices or any(x!=choices[0] for x in choices):raise ValueError('One unambiguous full size_m vector required')
    s=choices[0]
    if not isinstance(s,list) or len(s)!=3 or any(not number(x) or x<=0 for x in s):raise ValueError('Full width,height,depth must be finite positive metres')
    return dict(size_m=list(s))


def pose_answer(v,hfov):
    if not isinstance(v,dict):raise ValueError('Return azimuth_deg,distance_m,center_y_m,yaw_deg')
    out={}
    for k,aliases in dict(azimuth_deg=('azimuth_deg',),distance_m=('distance_m','range_m'),center_y_m=('center_y_m','y_m'),yaw_deg=('yaw_deg',)).items():
        values=[v[a] for a in aliases if a in v]
        if not values or any(x!=values[0] for x in values) or not number(values[0]):raise ValueError(k+' must be one finite scalar')
        out[k]=values[0]
    if not -180<=out['azimuth_deg']<=180 or abs(out['azimuth_deg'])<=hfov/2+1e-5:raise ValueError('azimuth_deg must be outside the original forward sector; 0=front, +/-180=rear')
    if out['distance_m']<=0:raise ValueError('distance_m must be positive')
    return out


def realize(size,pose,hfov):
    """Keep the predicted bearing, Y, size and yaw; derive enough ray distance
    for the complete box to clear one horizontal frustum face. This is a camera
    visibility bound, never a room boundary, support constraint or world sample.
    """
    w,h,d=size;a=math.radians(pose['yaw_deg']);sx=abs(math.cos(a))*w+abs(math.sin(a))*d;sz=abs(math.sin(a))*w+abs(math.cos(a))*d
    angle=math.radians(pose['azimuth_deg']);ux,uz=math.sin(angle),math.cos(angle);tx=math.tan(math.radians(hfov)/2);eps=1e-4
    faces=[('left',-ux-tx*uz,(sx+tx*sz)/2+eps),('right',ux-tx*uz,(sx+tx*sz)/2+eps),('rear',-uz,sz/2+eps)]
    candidates=[(b/k,name) for name,k,b in faces if k>1e-8]
    if not candidates:raise ValueError('Bearing does not admit a full outside-view box')
    minimum,face=min(candidates);requested=pose['distance_m'];used=max(requested,minimum)
    center=[used*ux,pose['center_y_m'],used*uz]
    return dict(center=center,size_aabb=[sx,h,sz],intrinsic_size=list(size),yaw_deg=pose['yaw_deg']),dict(
        requested_distance_m=requested,used_distance_m=used,visibility_minimum_distance_m=minimum,
        distance_changed=used!=requested,certificate_face=face,bearing_changed=False,size_changed=False,
        scope='whole_box_camera_visibility_only_no_room_or_support_model')


def review(observed,new,hfov,image_size):
    checks=[dict(id=o['track_id'],**view_check(o['center_local_m']['value'],o['size_aabb_local_m']['value'],hfov,image_size)) for o in new]
    hard=[c['id'] for c in checks if c['intersects_input_box_proxy'] or c['camera_inside_box_proxy']]
    all_objects=observed['objects']+new;new_ids={o['track_id'] for o in new};overlaps=[]
    for a,b in itertools.combinations(all_objects,2):
        if a['track_id'] not in new_ids and b['track_id'] not in new_ids:continue
        ca,cb=a['center_local_m']['value'],b['center_local_m']['value'];sa,sb=a['size_aabb_local_m']['value'],b['size_aabb_local_m']['value']
        if ca is None or cb is None or sa is None or sb is None:continue
        ext=[min(ca[k]+sa[k]/2,cb[k]+sb[k]/2)-max(ca[k]-sa[k]/2,cb[k]-sb[k]/2) for k in range(3)]
        if min(ext)>1e-8:overlaps.append(dict(a=a['track_id'],b=b['track_id'],volume_m3=math.prod(ext)))
    return dict(object_geometry_passed=not hard,blocking_visibility_ids=hard,objects=checks,overlap_candidates=overlaps,
        overlaps_are_advisory=True,reason='Box overlap alone cannot distinguish valid containment from real collision without shape/support data',
        dependencies_predicted=False,architecture_predicted=False,physical_validity_verified=False,semantics_verified=False)
