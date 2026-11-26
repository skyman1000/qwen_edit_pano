"""Jointly select local-level groups with scoped inventory and soft spatial evidence."""
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from . import functional_pano_closure_v6_8 as prior
from . import functional_pano_layout_v6_9 as legacy
from . import functional_pano_topology_v6_10 as topology

g = legacy.g
old = g.old
words = legacy.semantic
FIXTURES = {'bed','fireplace','bathtub','shower','toilet'}
CUE_FIXTURES = {'bed':('bed','headboard'), 'fireplace':('fireplace','fireplace mantel'),
                'bathtub':('bathtub',), 'shower':('shower enclosure','shower stall'), 'toilet':('toilet',)}
EDGE = legacy.FURNITURE_AT_EDGE | {'door','window','curtain','blinds','railing'}
PUBLIC = ('dormitory','dorm','hotel suite','hospital','showroom','communal','public restroom','spa')
BEAM_WIDTH = 10
# Which additional functions require first-hand local evidence even when the room type supports them.
LOCAL_NEEDS = {
    'display': ('picture','painting','artwork','display panel','information panel','wall decoration','exhibit'),
    'task_light': ('desk','reading','nightstand','table lamp','desk lamp','workbench'),
    'storage': ('cabinet','wardrobe','dresser','bookshelf','shelving','storage','closet','cubby'),
    'reading': ('book','books','bookshelf','reading','bookcase','desk'),
    'entry': ('doorway','door','entrance','threshold','foyer'),
}
MOTIF_FOR_ROLE = {'conversation':{'conversation','media'}, 'reading':{'reading','work'},
                  'dining':{'dining'}, 'preparation':{'preparation'}, 'working':{'work'}}
CUE_KINDS = {'display':{'display'}, 'storage':{'storage'}, 'reading':{'books'}, 'entry':{'opening'}}
ROLE_LABELS = dict(legacy.EXISTING, conversation={'sofa','seating'}, reading=set(), serving={'counter','cabinet'},
                   entry={'door'}, working=set(), dining=set())


@dataclass
class Candidate:
    placement: g.prior.Placement
    access: old.Box | None
    cost: float
    scale: float


def locally_served(engine, visual):
    counts = engine.local_counts.copy()
    for name, signals in CUE_FIXTURES.items():
        if not counts[name] and any(words.has(c['description'],signals) and c['kind'] not in topology.SHELL
                                    for c in visual['cues']):
            counts[name] = 1
    return counts


def soft_envelope(engine, remote):
    # A few foreground boxes along the same floor can inform weak scale/framing preferences.
    anchors = set(engine.calibration['anchor_ids']) - remote
    references = [box for box in engine.fixed if box.key in anchors]
    nominal = engine.radius
    reaches = {side:.84*nominal for side in engine.bounds}
    for side, sign in (('right',1),('left',-1)):
        extents = [sign*box.center[0]+box.half[0] for box in references if sign*box.center[0] > .12]
        if len(extents)>=2:
            reaches[side] = float(np.clip(np.quantile(extents,.75)+1.25,.55*nominal,nominal))
    engine.calibration['soft_center_reach_m'] = reaches
    engine.calibration['reach_sources'] = dict(lateral_box_ids=sorted(anchors),
                                                rear='scene_scale_prior_not_measured')
    return reaches


class Layout(g.Layout):
    def __init__(self, observed, f, primary, hfov, dims, visual, topo):
        # Preserve the existing coordinate/box contract and its renderer.
        empty = dict(primary, sectors={name:[] for name in primary['sectors']})
        super().__init__(observed, prior.legacy_layout_f(f), empty, hfov, dims)
        self.room = f
        self.visual = visual
        self.topo = topo
        self.reservations = []
        self.prior_fixed = len(observed['objects'])
        remote = set(topo['remote_object_ids'])
        self.local_counts = Counter(box.category for box in self.fixed[:self.prior_fixed] if box.key not in remote)
        if remote:
            local_observed = dict(observed, objects=[row for row in observed['objects'] if row['track_id'] not in remote])
            _, self.calibration = old.calibrated_context(local_observed, f['scale'])
            self.radius = self.calibration['placement_search_radius_m']
        self.current_visual = dict(visual, cues=[cue for cue in visual['cues'] if not topology.has_remote(cue)])
        self.served_fixtures = locally_served(self,self.current_visual)
        self.reaches = soft_envelope(self, remote)
        self.transit = [(old.bearing(legacy.heading(self,sec)), .86,.82*self.radius)
                        for sec,intent in self.intents.items() if intent=='passage']

    def eligible(self, box, fixed):
        if not old.horizontal_ok(box,self.tangent,self.radius,self.bounds,self.bounds):
            return False
        zone = g.prior.region(box, self.bounds)
        if zone is None or self.intents[zone]=='clear' or old.box_conflict(box,fixed) is not None:
            return False
        touches_transit = box.center[1]-box.half[1] < self.calibration['camera_y_floor_proxy_m']+1.95
        if touches_transit and box.category not in {'window','curtain','blinds'}:
            if any(legacy.corridor_crossing(box,axis,width,end) for axis,width,end in self.transit):
                return False
        return self.intents[zone]!='passage' or (box.category in EDGE and np.linalg.norm(box.center[[0,2]])>=.69*self.radius)


def nonlocal_category(engine, name):
    kind = {'gym_equipment':'exercise', 'bed':'sleeping','sink':'washing','shower':'washing','bathtub':'washing'}.get(name)
    return bool(kind and not engine.local_counts[name]
                and any(cue['kind']==kind and topology.has_remote(cue) for cue in engine.visual['cues'])
                and not any(cue['kind']==kind for cue in engine.current_visual['cues']))


def remove_covered(engine, group, used, communal):
    value = deepcopy(group)
    anchor = value['anchor']
    covered = set() if communal else {name for name in FIXTURES if engine.served_fixtures[name] or name in used}
    if anchor in covered:
        return None,'local_fixture_already_serves_use'
    if nonlocal_category(engine,anchor):
        return None,'only_remote_evidence_for_fixture'
    value['companions'] = [part for part in value['companions'] if part['category'] not in covered
                           and not nonlocal_category(engine,part['category'])]
    return value,None


def placement_options(engine, sector, group, prefer=0.):
    category = group['anchor']
    a0,a1 = engine.bounds[sector]
    perimeter = category in g.EDGE or engine.intents[sector]=='passage'
    preferred = g.prior.ANGULAR_PREFERENCE.get(group.get('bearing'),g.prior.DEFAULT_BEARING[sector])
    target = engine.reaches[sector]*(.97 if perimeter else {'inner':.50,'middle':.74,'outer':.91}[group['range']])
    if engine.intents[sector]=='passage':
        target = max(target,.81*engine.radius)
    floor = engine.calibration['camera_y_floor_proxy_m']
    grid = tuple(sorted(set(old.RADIAL_FRACTIONS + (.54,.68,.80,.91))))
    poses = {}
    for u in g.prior.ANGULAR_CANDIDATES:
        theta = a0+u*(a1-a0)
        axis = old.bearing(theta)
        nominal = old.shape(category,motif=group['motif'])
        if perimeter:
            nominal = g.prior.shape_at_edge(nominal,theta)
        for frac in grid:
            distance = frac*engine.radius
            if perimeter and frac<.61:
                continue
            for scale in (1.,.86,.74):
                size = nominal*np.array([scale,max(.91,scale),scale])
                center = axis*distance
                center[1] = old.center_height(category,size,floor)
                anchor = old.Box(category,center,size,group['key'])
                if not engine.eligible(anchor,engine.fixed):
                    continue
                boxes, indices = [anchor],[]
                for i,part in sorted(enumerate(group['companions']),key=lambda row:not row[1]['core']):
                    for child in g.prior.candidates_for_part(part,anchor,theta,floor,i):
                        if engine.eligible(child,engine.fixed+boxes):
                            child.key=f'{group["key"]}_{i}'
                            boxes.append(child)
                            indices.append(i)
                            break
                if any(part['core'] and i not in indices for i,part in enumerate(group['companions'])):
                    continue
                access = g.access_box(anchor,axis,floor)
                if not g.available(boxes,access,engine.fixed,engine.reservations) or (
                        access is not None and any(g.footprint_near(access, box) for box in boxes[1:])):
                    continue
                cost = (abs(distance-target)/engine.radius + .34*abs(u-preferred) + .50*(1-scale)
                        + .12*(len(group['companions'])-len(indices)) + prefer)
                cell = (min(2,int(3*u)),frac>=.68)
                if cell not in poses or cost<poses[cell].cost:
                    poses[cell] = Candidate(g.prior.Placement(sector,group,boxes,indices),access,float(cost),scale)
                break
    return sorted(poses.values(),key=lambda x:x.cost)


def choose(engine, requests, stage):
    # Candidate alternatives may come from distinct sectors. Keep competing assignments until jointly scored.
    frontier = [(0.,[],engine.fixed,engine.reservations)]
    placed = Counter(row.sector for row in engine.placed)
    order = sorted(range(len(requests)),key=lambda i:(-requests[i]['weight'],len(requests[i]['candidates'])))
    for i in order:
        request = requests[i]
        pool = list(frontier)
        for score, picked, fixed, reserved in frontier:
            used = {(item.placement.sector,item.placement.boxes[0].category) for _,item in picked}
            occupancies = placed + Counter(item.placement.sector for _,item in picked)
            for pose in request['candidates']:
                region = pose.placement.sector
                item = (region, pose.placement.boxes[0].category)
                if not g.available(pose.placement.boxes,pose.access,fixed,reserved):
                    continue
                duplicate = .19 if item in used else 0.
                crowding = .045*min(5,occupancies[region]) if stage=='secondary' else 0.
                cost = pose.cost + duplicate + crowding
                lanes = [pose.access] if pose.access is not None else []
                pool.append((score+request['weight']-cost,picked+[(i,pose)],fixed+pose.placement.boxes,reserved+lanes))
        frontier = sorted(pool,key=lambda state:state[0],reverse=True)[:BEAM_WIDTH]
    _, selected, engine.fixed, engine.reservations = frontier[0]
    picked = dict(selected)
    outcomes = []
    for i,request in enumerate(requests):
        pose = picked.get(i)
        meta = {key:value for key,value in request.items() if key not in ('candidates','weight')}
        if pose is None:
            outcomes.append(dict(meta,status='no_joint_pose' if request['candidates'] else 'no_candidate_pose'))
            continue
        row = pose.placement
        engine.proposed[row.sector]+=1
        engine.placed.append(row)
        result = dict(meta,status='placed',region=row.sector,group=row.group['key'],
                      categories=[box.category for box in row.boxes],scale=pose.scale,candidate_cost=pose.cost,stage=stage)
        if stage=='secondary':
            row.group['activity']=request['role']
            result.update(option=i)
        outcomes.append(result)
    return outcomes


def primary_layout(engine, plan):
    communal = words.has(engine.room['scene_use'],PUBLIC)
    accepted, removed, used = [],[],set()
    deferred = []
    for sector,groups in plan['sectors'].items():
        for row in groups:
            group, reason = remove_covered(engine,row,used,communal)
            if group is None:
                removed.append(dict(group=row['key'],category=row['anchor'],region=sector,reason=reason))
                if reason=='local_fixture_already_serves_use':
                    deferred.extend((sector,part) for part in row['companions'] if part['category'] in
                                    {'chest_of_drawers','cabinet','shelving','table','chair','lighting'} and part['relation'] in ('beside','across'))
                continue
            candidates = placement_options(engine,sector,group)
            if candidates and group['anchor'] in FIXTURES:
                used.add(group['anchor'])
            accepted.append(dict(group=group['key'],proposed_region=sector,candidates=candidates,weight=2.0))
    for sector,part in deferred:
        anchor = part['category']
        if any(row['candidates'] and row['candidates'][0].placement.boxes[0].category==anchor for row in accepted):
            continue
        # A removed singleton's realistic independent companion may fill a separate function.
        key = f'companion_{len(accepted):03}'
        group = dict(key=key, anchor=anchor, motif='single', range='middle', bearing=None,companions=[],
                     reason='Independent companion function of the observed fixture',activity=engine.room['directions'][sector]['use'])
        accepted.append(dict(group=key,proposed_region=sector,candidates=placement_options(engine,sector,group),weight=1.05))
    outcomes = choose(engine,accepted,'primary')
    engine.rejected.extend(removed+[row for row in outcomes if row['status']!='placed'])
    return dict(removed=removed,resolution=outcomes)


def role_is_served(engine, role):
    counts = legacy.current_count(engine)
    if any(row.group['motif'] in MOTIF_FOR_ROLE.get(role,set()) for row in engine.placed):
        return True
    return any(counts[name] for name in ROLE_LABELS.get(role,set()))


def extra_role_evidence(engine, f, profiles, options):
    current = dict(options)
    strong_exhibit = [row['id'] for row in engine.current_visual['cues'] if row['kind']=='display'
                      and words.has(row['description'],('display panel','information panel','sculpted figures','medallions'))]
    if strong_exhibit and f['cue_quality']!='architectural_only':
        current.setdefault('display',dict(family='exhibit',use_source='localized_visual_cue',visual_ids=strong_exhibit))
    if any(profile['family'] in ('living','bedroom') for profile in profiles):
        current.setdefault('reading',next(profile for profile in profiles if profile['family'] in ('living','bedroom')))
    if f['cue_quality']!='architectural_only':
        for claims in f['direction_activities'].values():
            for row in claims:
                role = row['role']
                if role not in {'storage','working','reading','preparation','serving','drying','grooming'}:
                    continue
                cue_ids = [item['id'] for item in engine.current_visual['cues'] if
                           words.has(item['description'],words.ROLE_SIGNALS.get(role,()))]
                if cue_ids:
                    current.setdefault(role,dict(family=f['scene_use'],use_source='regional_role_and_local_visual_cue',
                                                 visual_ids=cue_ids))
    return current.items()


def variants_for(role, engine, profile):
    variants = legacy.MOTIFS[role]
    if role=='display':
        inputs = [item['description'] for item in engine.current_visual['cues'] if item['id'] in profile['visual_ids']]
        if any(words.has(line,('display panel','information panel','floor plan diagram')) for line in inputs):
            return (('board_panel','single',(),'outer'),) + variants
    return variants


def secondary_layout(engine):
    f = engine.room
    options, profiles = legacy.role_proposals(engine,f,engine.current_visual)
    requests, rejected = [],[]
    for role,profile in extra_role_evidence(engine,f,profiles,options):
        if role_is_served(engine,role) or (role in {'grooming','exercise'} and any(
                    engine.local_counts[label] for label in ROLE_LABELS[role])):
            rejected.append(dict(role=role,reason='function_served'))
            continue
        support = [cue['id'] for cue in engine.current_visual['cues'] if
                   cue['kind'] in CUE_KINDS.get(role,set()) or words.has(cue['description'],LOCAL_NEEDS.get(role,()))]
        declared = {sector for sector,claims in f['direction_activities'].items() if any(
                    row['role']==role for row in claims)}
        if role in LOCAL_NEEDS and not support and not declared:
            rejected.append(dict(role=role,reason='specific_role_has_no_local_support'))
            continue
        poses = []
        for sector in legacy.candidate_regions(engine,f,role):
            branch = dict(f, directions=dict(f['directions'], **{sector:dict(f['directions'][sector],intent='furnished')}))
            for category,motif,parts,band in variants_for(role,engine,profile):
                if nonlocal_category(engine,category):
                    continue
                raw = dict(anchor=category,motif=motif,range=band,companions=[dict(category=c,relation=r) for c,r in parts],
                           reason=f'Distinct {role} need in the camera-level {profile["family"]} hypothesis.')
                key = f'need_{role}'
                groups = prior.p6.content(dict(directions={sector:[raw]}),branch,prefix=key)['sectors'][sector]
                if groups:
                    preference = (.13 if declared and sector not in declared else 0.) + (
                        .12 if engine.intents[sector]=='passage' else .05 if engine.intents[sector]=='uncertain' else 0.)
                    poses.extend(placement_options(engine,sector,groups[0],preference))
        requests.append(dict(role=role,evidence=profile,role_cues=support,candidates=sorted(poses,key=lambda x:x.cost),
                             weight=1.35 if support or declared else 1.12))
    outcomes = choose(engine,requests,'secondary')
    sites = engine.site_options()
    details = prior.surface_requests(engine,sites,f)
    engine.attach(details)
    return dict(profiles=profiles,declined=rejected,resolution=outcomes,surface_requests=details)
