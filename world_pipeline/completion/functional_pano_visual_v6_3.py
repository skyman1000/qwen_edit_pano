"""Short category labels for display; the saved world and its geometry are untouched."""
from copy import deepcopy

from ..common import read, write
from .assembly_taxonomy import vocabulary
from . import assembly_presentation_visual as base
from . import functional_pano_visual_v6_2 as previous
from .functional_pano_io_v11 import digest


def category_display(state):
    display=deepcopy(state);cats=vocabulary()['categories']
    for obj in display['objects']:
        cid=obj['category_id']['value'] if obj['category_id']['valid'] else None
        label=cats.get(str(cid),'unmapped')
        obj['raw_category']=label;obj['description']=label
    return display


def render_world(state,image,hfov,output,bounds=None):
    result=base.render_world(category_display(state),image,hfov,output,bounds)
    result.update(label_policy='instance code + dataset category only',
                  descriptions_drawn=False,saved_world_modified=False)
    write(output/'visual_validation.json',result)
    return result


def preview(state,hfov,original,folder):
    image=previous.preview(category_display(state),hfov,original,folder)
    binding=read(folder/'preview_binding.json')
    binding.update(state_sha256=digest(state),label_policy='instance code + dataset category only',
                   descriptions_drawn=False)
    write(folder/'preview_binding.json',binding)
    return image


def write_explanation(world,gallery):
    previous.write_explanation(world,gallery)
