"""Close spatially local function gaps around an already realized activity."""
from dataclasses import dataclass
import math

import numpy as np

from . import functional_pano_layout_v6_10 as previous
from . import functional_pano_topology_v6_10 as evidence

g = previous.g
old = previous.old
words = previous.words
TABLES = {'table','counter'}
STORAGE = {'cabinet','chest_of_drawers','shelving'}
SEATS = {'chair','sofa','seating','stool'}
SUPPORT = {'table','counter','cabinet','chest_of_drawers','shelving','bed'}
BATH_FIXTURES = {'sink','bathtub','shower'}
LOCAL_TASKS = {'reading','work','sleeping','conversation','media','dining','preparation','washing','display','exercise'}
CONTACT_TOLERANCE_M = .02

F_PROMPT = evidence.F_PROMPT + '''
For a furnished or plausible region, reason about how a person uses the space. Consider the basic use and
specific complementary functions: sitting and putting things down, task lighting, preparation and serving,
washing and drying, or viewing and resting. Only propose a function if this scene supports it. Distinguish
a floor object, a wall accessory, and an item on a visible or proposed support. An unseen direction is
unknown unless a real boundary or circulation cue supports leaving it clear.
'''
C_PROMPT = evidence.C_PROMPT + '''
You can propose complementary activities with distinct uses, even when they are in the same room.
Use independent physical groups only where reasonable. The deterministic solver can later fill a missing
task light, side surface or other small conditional need. A large list is not required. Preserve room style,
access and singleton fixtures already fulfilled by the local observation.
'''


def lower_floor_opportunities(f, visual):
    """An overhead cue can restrict height while leaving the floor extent unknown."""
    current = [cue for cue in visual['cues'] if not evidence.has_remote(cue)]
    seating = [cue['id'] for cue in current if cue['kind']=='seating']
    floor = [cue['id'] for cue in current if cue['kind']=='floor']
    headroom = [cue['id'] for cue in current if words.has(cue['description'],
                          ('sloped ceiling','sloped wooden ceiling','low ceiling','sloping ceiling','roof eaves'))]
    if f['cue_quality']=='architectural_only' or not (seating and floor and headroom):
        return f,[]
    opportunities = []
    directions = dict(f['directions'])
    for sector,row in directions.items():
        reason = row['reason']
        overhead = row['use']=='ceiling' or words.has(reason,('ceiling','eaves','rafters'))
        unknown = words.has(reason,('unseen','obscured','not visible','does not suggest','unknown','uncertain'))
        reserved = words.has(reason,('doorway','stairs','passage','access','walkway','circulation','wall at floor level'))
        if row['intent']=='clear' and overhead and unknown and not reserved:
            directions[sector] = dict(row,intent='uncertain')
            opportunities.append(dict(region=sector,seating=seating,floor=floor,headroom=headroom,
                                      original_direction=row,reason='overhead_cue_does_not_establish_floor_clearance'))
    return dict(f,directions=directions),opportunities


def furnish_low_floor(engine, opportunities):
    if not opportunities:
        return []
    requests = []
    floor = engine.calibration['camera_y_floor_proxy_m']
    for row in opportunities:
        sector = row['region']
        lower,upper = engine.bounds[sector]
        if any(g.prior.region(box,engine.bounds)==sector and box.category in TABLES|STORAGE
               for box in engine.fixed):
            continue
        key = f'low_floor_{sector}'
        group = dict(key=key,anchor='table',motif='single',bearing=None,range='middle',companions=[],
                     activity='low_floor_side_surface',reason='Low surface compatible with the observed seating and reduced headroom.')
        candidates = []
        size=old.shape('table','beside')
        for angular in (.40,.60,.26,.74):
            theta = lower+angular*(upper-lower)
            axis = old.bearing(theta)
            for radial in (.58,.47,.71):
                center = axis*(engine.radius*radial)
                center[1] = floor+size[1]/2
                box = old.Box('table',center,size,key)
                if fits_without_penetration(engine, box):
                    pose = g.prior.Placement(sector,group,[box],[])
                    cost = abs(radial-.58)+.3*abs(angular-.5)
                    candidates.append(previous.Candidate(pose,None,cost,1.))
        cues = list(dict.fromkeys(row['seating']+row['floor']+row['headroom']))
        requests.append(dict(role='low_floor_side_surface',role_cues=cues,
                             evidence=row,candidates=candidates,weight=.8))
    return previous.choose(engine,requests,'secondary')


@dataclass(frozen=True)
class Variant:
    category: str
    relation: str
    anchor: old.Box


@dataclass
class Need:
    role: str
    group: g.prior.Placement
    variants: list[Variant]
    antecedents: list[str]


def cue_ids(engine, *signals):
    current = engine.current_visual['cues']
    return [cue['id'] for cue in current if words.has(cue['description'], signals)]


def near(engine, anchor, categories, metres, *, between_edges=False):
    # Keep front boxes in collision tests. Related objects across a level or a portal
    # are excluded from logical role satisfaction, even if their rectangle is close.
    foreign = set(engine.topo['remote_object_ids'])
    neighbors = []
    for box in engine.fixed:
        if (box.category not in categories or box.key == anchor.key or box.key in foreign
                or abs(box.center[1]-anchor.center[1]) >= 1.15):
            continue
        distance = np.abs((box.center-anchor.center)[[0,2]])
        if between_edges:
            distance = np.maximum(0., distance-(box.half+anchor.half)[[0,2]])
        if np.linalg.norm(distance) < metres:
            neighbors.append(box)
    return neighbors


def room_kind(engine):
    text = engine.room['scene_use']
    for profile, (phrases, _, _, _) in previous.legacy.ROOMS.items():
        if words.has(text,phrases):
            return profile
    return None


def nearest(host, boxes):
    return sorted(boxes,key=lambda box:float(np.linalg.norm((host.center-box.center)[[0,2]])))


def activity_kind(placement, profile, visual_ids):
    motif=placement.group['motif']
    if motif in LOCAL_TASKS:
        return motif
    label=placement.boxes[0].category
    if label in BATH_FIXTURES or (profile=='bath' and label in TABLES|STORAGE):
        return 'washing'
    if label=='bed' or (profile=='bedroom' and label in {'table','chest_of_drawers','cabinet'}):
        return 'sleeping'
    if profile in ('study','living') and label in TABLES and visual_ids['reading']:
        return 'reading'
    if profile=='kitchen' and label in TABLES:
        return 'preparation'
    return None


def variants_on(category, hosts):
    return [Variant(category,'on_top',host) for host in hosts]


def derive(engine):
    f=engine.room
    if f['cue_quality']=='architectural_only' or words.has(f['scene_use'],previous.legacy.ARCH_ONLY):
        return []
    profile=room_kind(engine)
    signs = {
        'reading':cue_ids(engine,'book','books','reading','task lamp','desk','working'),
        'accent_light':cue_ids(engine,'table lamp','floor lamp','standing lamp','sconce','dimly lit'),
        'plants':cue_ids(engine,'potted plant','houseplant','plant','greenery in pot'),
        'appliance':cue_ids(engine,'toaster','kettle','coffee maker','microwave','blender','coffee machine'),
        'clothing':cue_ids(engine,'clothes','clothing','linen','garment','towels'),
        'exhibit':cue_ids(engine,'artwork','sculpture','medallions','display','information panel','painting'),
        'entry':cue_ids(engine,'shoe','shoes','boots','coat rack','coat hooks','mudroom','foyer'),
    }
    floor=engine.calibration['camera_y_floor_proxy_m']
    owns = {box.key:group.group['key'] for group in engine.placed for box in group.boxes}
    candidates = []
    for group in engine.placed:
        anchor=group.boxes[0]
        use=activity_kind(group,profile,signs)
        local_platforms=[box for box in group.boxes if box.category in SUPPORT and box.center[1]+box.half[1]-floor<1.38]
        hosts=[box for box in nearest(anchor,local_platforms) if box.category in TABLES|STORAGE]
        origin=[anchor.key, f'compiled_activity:{use}']
        if use in {'reading','work','sleeping'} and hosts and not near(engine,hosts[0],{'lighting'},1.25):
            candidates.append(Need('task_illumination',group,variants_on('lighting',hosts),origin+signs['reading']))
        if use in {'conversation','media'}:
            if anchor.category in SEATS and not near(engine,anchor,TABLES,.60,between_edges=True):
                candidates.append(Need('reachable_side_surface',group,[Variant('table','beside',anchor)],origin))
            if hosts and signs['accent_light'] and not near(engine,hosts[0],{'lighting'},1.35):
                candidates.append(Need('seating_illumination',group,variants_on('lighting',hosts),origin+signs['accent_light']))
        if use in {'reading','work'} and anchor.category in TABLES and not near(engine,anchor,SEATS,1.25):
            candidates.append(Need('task_seating',group,[Variant('chair','beside',anchor),Variant('stool','beside',anchor)],origin))
        if use in {'reading','work'} and signs['reading'] and not near(engine,anchor,STORAGE,1.65):
            if anchor.category in TABLES or any(box.category in TABLES for box in hosts):
                candidates.append(Need('reading_storage',group,[Variant('shelving','beside',anchor)],origin+signs['reading']))
        if use=='dining' and anchor.category in TABLES and not near(engine,anchor,STORAGE|{'counter'},1.55):
            candidates.append(Need('serving_surface',group,[Variant('cabinet','beside',anchor)],origin))
        if use=='washing' and not near(engine,anchor,{'towel'},1.35):
            # A real low support comes first. Towels can also go on a modeled wall-backed fixture.
            hanging=[Variant('towel','wall_beside',anchor)] if anchor.category in BATH_FIXTURES else []
            candidates.append(Need('drying_material',group,variants_on('towel',hosts)+hanging,origin))
        if use=='preparation' and signs['appliance'] and hosts and not near(engine,hosts[0],{'appliances'},1.45):
            candidates.append(Need('small_preparation_equipment',group,variants_on('appliances',hosts),
                                   origin+signs['appliance']))
        if use=='preparation' and anchor.category in TABLES and not near(engine,anchor,STORAGE,1.55):
            candidates.append(Need('preparation_storage',group,[Variant('cabinet','beside',anchor)],origin))
        if use=='sleeping' and signs['clothing'] and hosts and not near(engine,hosts[0],{'clothes'},1.3):
            candidates.append(Need('dressing_items',group,variants_on('clothes',hosts),origin+signs['clothing']))
        if use=='sleeping' and anchor.category=='bed' and not near(engine,anchor,{'cushion'},1.4):
            candidates.append(Need('bedding_detail',group,variants_on('cushion',[anchor]),origin))
        if use in {'conversation','reading','display'} and signs['plants'] and hosts and not near(engine,hosts[0],{'plant'},1.5):
            candidates.append(Need('potted_plant_detail',group,variants_on('plant',hosts),origin+signs['plants']))
        if use=='display' and signs['exhibit'] and profile=='exhibit' and not near(engine,anchor,SEATS,2.0):
            candidates.append(Need('exhibit_rest_point',group,[Variant('seating','beside',anchor),
                                    Variant('stool','beside',anchor)],origin+signs['exhibit']))
        if profile=='entry' and anchor.category in STORAGE and signs['entry'] and not near(engine,anchor,SEATS,1.45):
            candidates.append(Need('entry_seat',group,[Variant('stool','beside',anchor)],
                                   [anchor.key,'compiled_activity:entry',*signs['entry']]))
    return [need for need in candidates if need.variants and all(owns[item.anchor.key]==need.group.group['key']
                                                               for item in need.variants)]


def poses(engine, item):
    floor = engine.calibration['camera_y_floor_proxy_m']
    azimuth = old.angle_of(item.anchor.center)
    if item.relation=='wall_beside':
        # A possible wall accessory inherits a backing proxy only for perimeter candidates.
        distance = np.linalg.norm(item.anchor.center[[0,2]])
        if distance < .65*engine.radius:
            return
        theta = old.bearing(azimuth)
        side = np.array([theta[2],0.,-theta[0]])
        size = g.prior.shape_at_edge(old.shape(item.category),azimuth)
        for sign in (1,-1):
            center = item.anchor.center + sign*side*(old.support_extent(item.anchor,side)+.42)
            center[1] = floor+1.38
            yield old.Box(item.category,center,size)
        return
    yield from g.prior.candidates_for_part(dict(category=item.category,relation=item.relation),item.anchor,azimuth,floor,0)
    if item.relation=='beside' and item.category in STORAGE:
        # Explore the remaining sides of the activity zone if the main lateral poses are occupied.
        yield from g.prior.candidates_for_part(dict(category=item.category,relation='around'),item.anchor,azimuth,floor,0)


def fits_without_penetration(engine, box):
    if not engine.eligible(box,engine.fixed):
        return False
    low,high = box.center-box.half,box.center+box.half
    return not any(np.all(np.minimum(high,peer.center+peer.half)-np.maximum(low,peer.center-peer.half)
                          > CONTACT_TOLERANCE_M) for peer in engine.fixed)


def realized_near(engine, result, need):
    member = result['child_key']
    categories = {item.category for item in need.variants}
    surface = need.role=='reachable_side_surface'
    return result['category'] in categories and any(
        box.key==member for box in near(engine,need.group.boxes[0],categories,.60 if surface else 1.6,between_edges=surface))


def complete(engine):
    # Re-measure before committing each role. Earlier roles may already satisfy or occupy a later site.
    selected=[]
    for need in derive(engine):
        group=need.group
        meta=dict(role=need.role,group=group.group['key'],antecedents=need.antecedents)
        if any(realized_near(engine,row,need) for row in selected if row['status']=='placed'):
            selected.append(dict(meta,status='already_served_by_neighboring_station'))
            continue
        found=None
        for item in need.variants:
            options=list(poses(engine,item))
            for box in options:
                standing = g.access_box(box,old.bearing(old.angle_of(box.center)),
                                        engine.calibration['camera_y_floor_proxy_m']) if item.relation=='beside' else None
                if not fits_without_penetration(engine,box) or not g.available([box],standing,engine.fixed,engine.reservations):
                    continue
                found=item,box,standing
                break
            if found:
                break
        if found is None:
            selected.append(dict(meta,status='no_compatible_support_or_position'))
            continue
        item,box,standing=found
        index=len(group.group['companions'])
        box.key=f'{group.group["key"]}_{index}'
        relation='beside' if item.relation=='wall_beside' else item.relation
        member=dict(category=box.category,relation=relation,core=False,origin='activity_affordance',
                    parent_key=item.anchor.key,affordance=need.role)
        if relation=='on_top':
            member['support_key']=item.anchor.key
        group.group['companions'].append(member)
        group.indices.append(index)
        group.boxes.append(box)
        engine.fixed.append(box)
        if standing is not None:
            engine.reservations.append(standing)
        selected.append(dict(meta,status='placed',category=box.category,parent_key=item.anchor.key,child_key=box.key,
                             relation=item.relation,region=g.prior.region(box,engine.bounds)))
    return selected
