"""E1b: reviewed optional horizontal intents; fixed inventory, Y, size and yaw.

The semantic gate is a fallible LM judgement, never a physical/causal certificate.
"""
from copy import deepcopy
import math

import numpy as np
from scipy.linalg import qr
from scipy.optimize import Bounds, LinearConstraint, linprog, minimize

from ..common import finite_vector
from . import joint_translation_contracts as old

POLICY = dict(old.POLICY, axes_mutable=['x','z'], Y_frozen=True,
              semantic_gate='explicit_allow_only_missing_or_uncertain_not_executed',
              no_new_overlap_exemptions=True, numerical_feasibility='HiGHS_before_SLSQP')


def interval(value, name, nonnegative=False):
    if not finite_vector(value,2) or value[0]>value[1] or (nonnegative and value[0]<0):
        raise ValueError(name+' needs a finite ordered [min,max] in metres')
    return list(value)


def proposal(value, state, observed):
    if not isinstance(value,dict) or set(value)!={'intents'} or not isinstance(value['intents'],list) or len(value['intents'])>256:
        raise ValueError('Return only intents: an optional array, at most 256 rows')
    bank=old.objects(state); new=set(bank)-set(old.objects(observed)); records=[]; counts={}
    for raw in value['intents']:
        if isinstance(raw,dict) and isinstance(raw.get('id'),str): counts[raw['id']]=counts.get(raw['id'],0)+1
    for index,raw in enumerate(value['intents']):
        record=dict(index=index,raw=deepcopy(raw),accepted=None)
        try:
            if not isinstance(raw,dict): raise ValueError('Intent must be an object')
            rid,a,b,kind=raw.get('id'),raw.get('a'),raw.get('b'),raw.get('type')
            if not isinstance(rid,str) or not rid.strip() or len(rid)>64 or counts[rid]!=1:
                raise ValueError('Unique nonempty intent id required')
            if not isinstance(a,str) or a not in new or not isinstance(b,str) or b not in bank or a==b:
                raise ValueError('a must be NEW, b a different exact existing ID')
            for oid in (a,b):
                if not finite_vector(bank[oid]['center_local_m']['value'],3) or not finite_vector(bank[oid]['size_aabb_local_m']['value'],3):
                    raise ValueError('Reference geometry unavailable')
            purpose=raw.get('purpose')
            if not isinstance(purpose,str) or not purpose.strip() or len(purpose)>240:
                raise ValueError('purpose needs a short functional placement intention, at most 240 chars')
            clean=dict(id=rid,type=kind,a=a,b=b,purpose=purpose)
            allowed=set(clean)
            if kind=='beside':
                allowed|={'axis','side','gap_m','cross_offset_m'}
                if raw.get('axis') not in ('x','z') or raw.get('side') not in ('positive','negative'):
                    raise ValueError('Use camera x|z and positive|negative for a relative to b')
                clean.update(axis=raw['axis'],side=raw['side'],gap_m=interval(raw.get('gap_m'),'gap_m',True),
                    cross_offset_m=interval(raw.get('cross_offset_m'),'cross_offset_m'))
            elif kind=='relative_window':
                allowed|={'offset_x_m','offset_z_m'}
                clean.update(offset_x_m=interval(raw.get('offset_x_m'),'offset_x_m'),
                    offset_z_m=interval(raw.get('offset_z_m'),'offset_z_m'))
            else:
                raise ValueError('This controlled experiment supports beside or relative_window, with fixed Y')
            if set(raw)!=allowed: raise ValueError('Unexpected/missing fields; fixed attributes cannot be rewritten')
            record['accepted']=clean
        except (ValueError,TypeError,KeyError) as exc:
            record['error']=str(exc)
        records.append(record)
    return dict(records=records,errors=[dict(index=r['index'],error=r['error']) for r in records if r['accepted'] is None])


def review_answer(value, intents):
    if not isinstance(value,dict) or set(value)!={'decisions'} or not isinstance(value['decisions'],list):
        raise ValueError('Return decisions array')
    wanted={r['id'] for r in intents}; answers={}; errors=[]; duplicated=set();seen=set()
    for row in value['decisions']:
        # Count a known ID even on a malformed row. A later valid row must not
        # silently turn an ambiguous duplicated decision into authorization.
        rid=row.get('id') if isinstance(row,dict) else None
        if isinstance(rid,str) and rid in wanted:
            if rid in seen:duplicated.add(rid)
            seen.add(rid)
        try:
            if not isinstance(row,dict) or set(row)!={'id','decision','reason'}: raise ValueError('decision needs id,decision,reason')
            rid=row['id']
            if not isinstance(rid,str) or rid not in wanted: raise ValueError('Unknown review ID')
            if row['decision'] not in ('allow','reject','uncertain'): raise ValueError('decision needs allow|reject|uncertain')
            if not isinstance(row['reason'],str) or not row['reason'].strip() or len(row['reason'])>400: raise ValueError('Short review reason required')
            answers[rid]=deepcopy(row)
        except (ValueError,TypeError,KeyError) as exc: errors.append(str(exc))
    for rid in wanted:
        if rid not in answers or rid in duplicated:
            answers[rid]=dict(id=rid,decision='uncertain',reason='Missing or duplicate review; not executed')
    return dict(decisions=[answers[r['id']] for r in intents],errors=errors,
                model_judgement_only=True,semantics_verified=False)


def gate(parsed, reviewed):
    decisions={r['id']:r['decision'] for r in reviewed['decisions']}
    return [r['accepted'] for r in parsed['records'] if r['accepted'] and decisions.get(r['accepted']['id'])=='allow']


def preserve(before, after, observed, hfov, image_size):
    result=old.preserve_invariants(before,after,observed,hfov,image_size)
    n=len(observed['objects'])  # The observed prefix, including unknown fields, is already immutable.
    if any(a['center_local_m']['value'][1]!=b['center_local_m']['value'][1] for a,b in zip(before['objects'][n:],after['objects'][n:])):
        raise ValueError('Y changed in horizontal-only experiment')
    return result


def solve(state, observed, intents, hfov, image_size):
    preserve(state,state,observed,hfov,image_size)
    result=deepcopy(state); bank=old.objects(state); out=old.objects(result)
    ids=[o['track_id'] for o in state['objects'][len(observed['objects']):]]; new=set(ids); parent={i:i for i in ids}
    def find(i):
        while parent[i]!=i: i=parent[i]
        return i
    for r in intents:
        if r['b'] in new: parent[find(r['a'])]=find(r['b'])
    groups={}
    for i in ids: groups.setdefault(find(i),[]).append(i)
    scale=float(np.median([max(bank[i]['size_aabb_local_m']['value']) for i in ids])) if ids else 1.
    if not math.isfinite(scale) or scale<=0: raise ValueError('Invalid translation scale')
    audits=[]; component={}
    for ci,members in enumerate(groups.values()):
        component.update({i:ci for i in members}); rules=[r for r in intents if r['a'] in members]
        audit=dict(ids=members,rules=rules,status='unchanged',max_displacement_m=0.)
        audits.append(audit)
        if not rules: continue
        index={i:j for j,i in enumerate(members)}; dim=len(members)*2
        radii={i:POLICY['trust_multiplier']*max(scale,max(bank[i]['size_aabb_local_m']['value'])) for i in members}
        bound=np.array([radii[i]/scale for i in members for _ in range(2)])
        matrix=[]; lows=[]; highs=[]; faces={}
        def row(terms,lo=-np.inf,hi=np.inf):
            coeff=np.zeros(dim); constant=0.
            for oid,axis,factor in terms:
                constant+=factor*bank[oid]['center_local_m']['value'][axis]
                if oid in index: coeff[2*index[oid]+(0 if axis==0 else 1)]+=factor*scale
            matrix.append(coeff);lows.append(lo-constant);highs.append(hi-constant)
        try:
            tx=math.tan(math.radians(hfov)/2)
            for oid in members:
                x,_,z=bank[oid]['center_local_m']['value'];sx,_,sz=bank[oid]['size_aabb_local_m']['value']
                margin,face=max([((-x-tx*z-(sx+tx*sz)/2)/math.hypot(1.,tx),'left'),
                    ((x-tx*z-(sx+tx*sz)/2)/math.hypot(1.,tx),'right'),(-z-sz/2,'rear')])
                if margin<=0: raise ValueError('No initial horizontal visibility certificate')
                faces[oid]=face;eps=min(POLICY['visibility_margin_m'],margin/2)
                if face=='rear': row([(oid,2,-1.)],lo=sz/2+eps)
                else: row([(oid,0,-1. if face=='left' else 1.),(oid,2,-tx)],lo=(sx+tx*sz)/2+eps)
            for r in rules:
                a,b=r['a'],r['b']
                if r['type']=='beside':
                    axis=0 if r['axis']=='x' else 2; other=2-axis; sign=1. if r['side']=='positive' else -1.
                    half=(bank[a]['size_aabb_local_m']['value'][axis]+bank[b]['size_aabb_local_m']['value'][axis])/2
                    row([(a,axis,sign),(b,axis,-sign)],lo=half+r['gap_m'][0],hi=half+r['gap_m'][1])
                    row([(a,other,1.),(b,other,-1.)],lo=r['cross_offset_m'][0],hi=r['cross_offset_m'][1])
                else:
                    for axis,key in ((0,'offset_x_m'),(2,'offset_z_m')):
                        row([(a,axis,1.),(b,axis,-1.)],lo=r[key][0],hi=r[key][1])
            A=np.asarray(matrix);lo=np.asarray(lows);hi=np.asarray(highs)
            if not np.isfinite(A).all() or np.isnan(lo).any() or np.isnan(hi).any() or not np.isfinite(bound).all():
                raise ValueError('Nonfinite constraint arithmetic')
            eq=np.isfinite(lo)&np.isfinite(hi)&(lo==hi);upper=np.isfinite(hi)&~eq;lower=np.isfinite(lo)&~eq
            ub=np.vstack([A[upper],-A[lower]]);rhs=np.concatenate([hi[upper],-lo[lower]])
            feasible=linprog(np.zeros(dim),A_ub=ub if len(ub) else None,b_ub=rhs if len(rhs) else None,
                A_eq=A[eq] if np.any(eq) else None,b_eq=lo[eq] if np.any(eq) else None,
                bounds=list(zip(-bound,bound)),method='highs')
            audit.update(linear_feasible=bool(feasible.success),linear_status=int(feasible.status),visibility_faces=faces,trust_radii_m=radii)
            if not feasible.success: raise ValueError('Selected interval relations infeasible within visibility/trust bounds')
            constraints=[]
            if np.any(eq):
                E=A[eq];target=lo[eq];rank=np.linalg.matrix_rank(E)
                if rank:
                    _,_,p=qr(E.T,pivoting=True,mode='economic');select=p[:rank]
                    constraints.append(LinearConstraint(E[select],target[select],target[select]))
            if np.any(~eq):constraints.append(LinearConstraint(A[~eq],lo[~eq],hi[~eq]))
            answer=minimize(lambda u:.5*float(u@u),feasible.x,jac=lambda u:u,method='SLSQP',
                bounds=Bounds(-bound,bound),constraints=constraints,
                options=dict(ftol=POLICY['solver_ftol'],maxiter=POLICY['max_iterations']))
            v=A@answer.x;violation=max(float(np.max(np.maximum(lo-v,0.))),float(np.max(np.maximum(v-hi,0.))))
            audit.update(solver_message=str(answer.message),iterations=int(answer.nit),
                max_constraint_violation_m=violation if math.isfinite(violation) else None)
            if not answer.success or not np.isfinite(answer.x).all() or not math.isfinite(violation) or violation>POLICY['feasibility_tolerance_m']:
                raise ValueError('Numerical solution not verified')
            if np.any(np.abs(answer.x)>bound+1e-8):raise ValueError('Trust bound violated')
            trial=deepcopy(result);tb=old.objects(trial)
            for oid,j in index.items():
                center=deepcopy(bank[oid]['center_local_m']['value'])
                for k,axis in enumerate((0,2)):
                    d=float(answer.x[2*j+k]*scale)
                    if abs(d)>1e-8:center[axis]+=d
                tb[oid]['center_local_m']['value']=center
            preserve(state,trial,observed,hfov,image_size)
            for oid in members:out[oid]['center_local_m']['value']=deepcopy(tb[oid]['center_local_m']['value'])
            audit.update(status='accepted',max_displacement_m=max(float(np.linalg.norm(np.array(out[i]['center_local_m']['value'])-bank[i]['center_local_m']['value'])) for i in members))
        except (ValueError,TypeError,KeyError,ArithmeticError,np.linalg.LinAlgError) as exc:
            audit.update(status='infeasible_original_retained',error=str(exc))
    old_pairs=old.overlaps(state,observed)
    while True:
        fresh=old.overlaps(result,observed)-old_pairs
        if not fresh:break
        affected={component[i] for pair in fresh for i in pair if i in new and audits[component[i]]['status']=='accepted' and audits[component[i]]['max_displacement_m']>1e-8}
        if not affected:raise ValueError('New overlap without a movable component')
        for ci in affected:
            for oid in audits[ci]['ids']:out[oid]['center_local_m']['value']=deepcopy(bank[oid]['center_local_m']['value'])
            audits[ci].update(status='new_overlap_original_retained',introduced_overlap_pairs=[list(p) for p in sorted(fresh)])
    review=preserve(state,result,observed,hfov,image_size)
    changes=[dict(id=i,before=bank[i]['center_local_m']['value'],after=out[i]['center_local_m']['value']) for i in ids if out[i]['center_local_m']['value']!=bank[i]['center_local_m']['value']]
    return result,dict(components=audits,changes=changes,relation_count=len(intents),
        rejected_components=sum(a['status'].endswith('retained') for a in audits),
        before_overlap_pairs=[list(p) for p in sorted(old_pairs)],after_overlap_pairs=[list(p) for p in sorted(old.overlaps(result,observed))],
        object_geometry_passed=review['object_geometry_passed'],Y_preserved=True,policy=POLICY,
        semantics_verified=False,physical_validity_verified=False)


PROPOSE = '''Propose sparse functional HORIZONTAL placement intentions for ONE existing hidden-world hypothesis.
Inventory, F, all observed objects, names, category IDs, dimensions, yaw and ALL Y coordinates are READ ONLY.
Think about how the objects jointly serve F, using their specific physical names, not merely coarse categories.
Return only {"intents":[...]}. Empty is legal; each object may have no relation. No object-count or direction quota.
Each intent needs a unique id, a=an exact NEW ID, b=a different existing NEW/OBSERVED ID, and purpose (short functional use, <=240 chars).
Two forms:
{"id":"r1","type":"beside","a":"ID","b":"ID","axis":"x","side":"positive","gap_m":[0.05,0.3],"cross_offset_m":[-0.3,0.3],"purpose":"..."}
axis is x or z; side positive or negative in CAMERA coordinates (X right, Z forward), a relative to b.
gap_m is an ordered nonnegative [min,max] for the gap between WHOLE AABB faces on that axis, NOT centre distance.
cross_offset_m is the ordered signed [min,max] for a centre minus b centre on the OTHER horizontal axis (z if axis=x, x if axis=z).
{"id":"r2","type":"relative_window","a":"ID","b":"ID","offset_x_m":[-0.5,0.5],"offset_z_m":[0.2,0.4],"purpose":"..."}
relative_window constrains a centre minus b centre on X/Z; it is a rectangle of admissible offsets, NOT a Euclidean distance or face gap.
These numeric values are examples of the schema, not preferred placements. Choose ranges for the fixed sizes and selected joint use.
Keep already plausible arrangements. Select only meaningful corrections; compatible AABB overlap is not automatically a mistake.
Use beside when two independent entities should be adjacent; relative_window can express bounded relative placement without insisting on complete separation.
No top/bottom/height changes, support graph, containment exemptions, walls, room bounds, floor, or new objects.
Unknown room boundaries and camera Y are not gravity evidence. If the defect is purely height or size, leave it unchanged in this controlled experiment.
Do not move instances from the photographed area. Original observations and unselected objects remain fixed unless jointly connected by selected intents.
F is a hypothesis about surrounding use, not proof that an adjacent room exists. Omit an intent when uncertain.'''

REVIEW = '''Critically review each proposed HORIZONTAL intent against F, exact entity names, fixed geometry and ordinary joint use.
This is a fresh check; the proposer's purpose is an untrusted claim. Numerical feasibility alone does not justify an intent.
Do the chosen pair and signed relative ranges support the proposed function, rather than just eliminating box overlap?
Reject a clear functional mismatch, reversed a/b meaning, implausible adjacency, or confusing centre intervals and face gaps.
Use uncertain if the intended use/ranges cannot be justified; special storage scenarios need support from F.
Camera X/Z are not object-facing directions; Y is fixed, not a verified floor. No judgement of real hidden truth or calibrated confidence.
For EVERY supplied intent ID return exactly one row: {"decisions":[{"id":"r1","decision":"allow|reject|uncertain","reason":"short reason"}]}.
Allow only if both the functional pairing and the stated numerical meaning are coherent. Do not invent new intents, objects, positions or other fields.
Your decision controls whether that intent enters the numerical solver. It is not explanatory text appended after generation.'''
