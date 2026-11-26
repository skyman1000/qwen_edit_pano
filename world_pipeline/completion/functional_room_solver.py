"""Deterministic room/wall constrained refinement of one fixed inventory.

The room is an explicit rectangular hypothesis, never a measured floorplan.
MILP preserves identities, intrinsic dimensions, installation and observed boxes.
"""
from copy import deepcopy
import itertools
import math

import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint

from .assembly_layout import overlap_pairs
from .assembly_panorama_geometry import region_satisfied


def room_from_margins(value,observed):
    keys={'left_margin_m','right_margin_m','rear_margin_m','front_margin_m'}
    if not isinstance(value,dict) or set(value)!=keys:raise ValueError('Return exactly the four room margin fields')
    if any(type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in value.values()):raise ValueError('Room margins must be finite positive metre values')
    boxes=observed['objects'];xs=[0.];zs=[0.]
    for o in boxes:
        c=o['center_local_m']['value'];s=o['size_aabb_local_m']['value']
        xs.extend([c[0]-s[0]/2,c[0]+s[0]/2]);zs.extend([c[2]-s[2]/2,c[2]+s[2]/2])
    return dict(x_min=min(xs)-value['left_margin_m'],x_max=max(xs)+value['right_margin_m'],
        z_min=min(zs)-value['rear_margin_m'],z_max=max(zs)+value['front_margin_m'],
        margins=deepcopy(value),kind='rectangular_local_envelope_hypothesis',measured=False,
        scope='assumed_connected_local_space_containing_camera_and_fixed_observed_AABBs_not_recovered_true_floorplan')


def refine(state,observed,world,geometric,room,hfov):
    original=deepcopy(state);state=deepcopy(state);oldn=len(observed['objects']);new=state['objects'][oldn:];contracts={o['id']:o for o in world['objects']}
    groups={g['key']:g for g in geometric['groups']};regions={o['id']:groups[o['group']]['layout_region'] for o in geometric['objects']}
    ids=[o['track_id'] for o in new];index={oid:i for i,oid in enumerate(ids)}
    boxes={o['track_id']:dict(id=o['track_id'],center=list(o['center_local_m']['value']),size=list(o['size_aabb_local_m']['value'])) for o in new}
    old={o['track_id']:dict(id=o['track_id'],center=o['center_local_m']['value'],size=o['size_aabb_local_m']['value']) for o in observed['objects']}
    orientation_changes=[];wall_contacts={}
    for obj in new:
        oid=obj['track_id']
        if contracts[oid]['attachment']['kind']!='wall':continue
        region=regions[oid];yaw={'left':90.,'right':-90.,'rear':0.}[region]
        before=obj['orientation_yaw_camera_deg']['value'];delta=math.radians(yaw-before)
        root=boxes[oid]['center'];desc=[]
        for child in new:
            node=child['track_id'];seen=set()
            while node in contracts and node not in seen:
                seen.add(node)
                if node==oid:desc.append(child);break
                node=contracts[node]['attachment']['host']
        for child in desc:
            cid=child['track_id'];x=boxes[cid]['center'][0]-root[0];z=boxes[cid]['center'][2]-root[2]
            boxes[cid]['center'][0]=root[0]+math.cos(delta)*x+math.sin(delta)*z
            boxes[cid]['center'][2]=root[2]-math.sin(delta)*x+math.cos(delta)*z
            angle=child['orientation_yaw_camera_deg']['value']+(yaw-before);a=math.radians(angle)
            w,h,d=child['intrinsic_size_m']['value'];boxes[cid]['size']=[abs(math.cos(a))*w+abs(math.sin(a))*d,h,abs(math.sin(a))*w+abs(math.cos(a))*d]
            child['orientation_yaw_camera_deg']['value']=angle
        orientation_changes.append(dict(id=oid,before_yaw=before,derived_yaw=yaw,reason='align_frozen_intrinsic_box_with_declared_wall_normal'))
        wall_contacts[oid]=dict(side=region,axis=0 if region!='rear' else 2,
            coordinate=room['x_min'] if region=='left' else room['x_max'] if region=='right' else room['z_min'])
    n=len(ids);centres=np.array([[boxes[i]['center'][d] for d in (0,2)] for i in ids]).ravel()
    lower=[];upper=[]
    for oid in ids:
        s=boxes[oid]['size'];lower.extend([room['x_min']+s[0]/2,room['z_min']+s[2]/2]);upper.extend([room['x_max']-s[0]/2,room['z_max']-s[2]/2])
    if any(a>b for a,b in zip(lower,upper)):return original,dict(passed=False,error='Fixed object dimensions do not fit the declared room hypothesis')
    bounds={oid:([(lower[2*j],upper[2*j]),(lower[2*j+1],upper[2*j+1])]) for oid,j in index.items()}
    for oid,b in old.items():bounds[oid]=[(b['center'][0],b['center'][0]),(b['center'][2],b['center'][2])]
    pairs=[];allboxes=old|boxes
    for a,b in itertools.combinations(allboxes,2):
        if a not in boxes and b not in boxes:continue
        aa,bb=allboxes[a],allboxes[b]
        if min(aa['center'][1]+aa['size'][1]/2,bb['center'][1]+bb['size'][1]/2)-max(aa['center'][1]-aa['size'][1]/2,bb['center'][1]-bb['size'][1]/2)<=1e-8:continue
        child=contracts.get(a) if contracts.get(a,{}).get('attachment',{}).get('host')==b else contracts.get(b) if contracts.get(b,{}).get('attachment',{}).get('host')==a else None
        if child and child['attachment']['kind'] in ('seat','shelf','hang'):continue
        pairs.append((a,b))
    near=[r for r in world.get('relations',[]) if r['kind']=='near' and r['source'] in allboxes and r['target'] in allboxes]
    binary_end=4*n+4*len(pairs);nv=binary_end+2*len(near);cost=np.zeros(nv);cost[2*n:4*n]=1.;cost[binary_end:]=1.
    lo=np.r_[lower,np.zeros(2*n),np.zeros(4*len(pairs)),np.zeros(2*len(near))]
    hi=np.r_[upper,np.full(2*n,np.inf),np.ones(4*len(pairs)),np.full(2*len(near),np.inf)]
    integer=np.zeros(nv);integer[4*n:binary_end]=1.;rows=[];lhs=[];rhs=[]
    def add(coeff,low=-np.inf,high=np.inf):rows.append(coeff);lhs.append(low);rhs.append(high)
    def expr(oid,axis):
        row=np.zeros(nv)
        if oid in index:row[2*index[oid]+axis]=1.;return row,0.
        return row,old[oid]['center'][(0,2)[axis]]
    for j in range(2*n):
        for sign in (-1,1):
            row=np.zeros(nv);row[j]=sign;row[2*n+j]=1.;add(row,sign*centres[j])
    tx=math.tan(math.radians(hfov)/2)
    for oid in ids:
        x,_=expr(oid,0);z,_=expr(oid,1);sx,_,sz=boxes[oid]['size'];region=regions[oid]
        if region=='rear':add(-z,sz/2+1e-5)
        else:
            sign=1 if region=='right' else -1;add(sign*x,sx/2+1e-5);add(sign*x-tx*z,(sx+tx*sz)/2+1e-5)
        if oid in wall_contacts:
            contact=wall_contacts[oid];axis=0 if contact['axis']==0 else 1;row,_=expr(oid,axis)
            position=contact['coordinate']+(-1 if contact['side']=='right' else 1)*boxes[oid]['size'][contact['axis']]/2
            add(row,position,position)
        at=contracts[oid]['attachment'];host=at['host']
        if host and at['kind'] in ('top','seat','shelf','hang'):
            for axis,dim in enumerate((0,2)):
                child,cc=expr(oid,axis);parent,pc=expr(host,axis);diff=child-parent;constant=cc-pc
                if at['kind']=='hang':
                    distance=boxes[oid]['center'][dim]-allboxes[host]['center'][dim];add(diff,distance-constant,distance-constant)
                else:
                    extent=allboxes[host]['size'][dim]/2-1e-5;add(diff,-extent-constant,extent-constant)
    for j,(a,b) in enumerate(pairs):
        for k,(axis,sign) in enumerate(((0,1),(0,-1),(1,1),(1,-1))):
            ar,ac=expr(a,axis);br,bc=expr(b,axis);constant=sign*(ac-bc);row=sign*(ar-br)
            dim=(0,2)[axis];sep=(allboxes[a]['size'][dim]+allboxes[b]['size'][dim])/2+1e-4
            amin,amax=bounds[a][axis];bmin,bmax=bounds[b][axis];minimum=amin-bmax if sign==1 else bmin-amax
            big=max(0.,sep-minimum);row[4*n+4*j+k]=-big;add(row,sep-big-constant)
        row=np.zeros(nv);row[4*n+4*j:4*n+4*j+4]=1.;add(row,1.)
    for j,r in enumerate(near):
        a,b=r['source'],r['target']
        for axis,dim in enumerate((0,2)):
            ar,ac=expr(a,axis);br,bc=expr(b,axis);half=(allboxes[a]['size'][dim]+allboxes[b]['size'][dim])/2
            for sign in (-1,1):
                row=-sign*(ar-br);row[binary_end+2*j+axis]=1.;add(row,sign*(ac-bc)-half)
    fit=milp(cost,integrality=integer,bounds=Bounds(lo,hi),constraints=LinearConstraint(np.array(rows),np.array(lhs),np.array(rhs)),
        options=dict(time_limit=30.,mip_rel_gap=0.))
    if fit.x is None:return original,dict(passed=False,error='Room/wall/collision constraints are infeasible or no solution found within budget',solver_status=int(fit.status),message=fit.message)
    x=fit.x;residual=np.array(rows)@x
    if np.any(residual<np.array(lhs)-2e-5) or np.any(residual>np.array(rhs)+2e-5) or np.any(x<lo-2e-5) or np.any(x>hi+2e-5):return original,dict(passed=False,error='Numerical room solution violates declared constraints')
    for obj in new:
        oid=obj['track_id'];j=index[oid];box=boxes[oid];box['center'][0]=float(x[2*j]);box['center'][2]=float(x[2*j+1])
        obj['center_local_m'].update(value=box['center'],source='room_constrained_layout_hypothesis',method='deterministic_MILP_fixed_inventory')
        obj['size_aabb_local_m']['value']=box['size']
    overlaps,intentional=overlap_pairs(old|boxes,set(boxes),contracts)
    regions_ok=all(region_satisfied(boxes[oid],regions[oid],hfov) for oid in ids)
    return state,dict(passed=not overlaps and regions_ok,solver_status=int(fit.status),optimal=bool(fit.success),
        wall_contacts=wall_contacts,wall_orientation_derivations=orientation_changes,final_overlaps=overlaps,
        intentional_host_envelope_overlaps=intentional,regions_preserved=regions_ok,observed_preserved=True,
        intrinsic_sizes_changed=False,inventory_changed=False,physical_geometry_verified=False,
        near_relation_count=len(near),objective='L1_position_displacement_plus_declared_surface_gaps_in_metres_not_a_probability',
        scope='one_fixed_inventory_XZ_refinement_under_explicit_room_hypothesis_not_world_sampling')
