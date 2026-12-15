import bpy
import xml.etree.ElementTree as ET
from .nns_model import NitroModel, nitro_texture_path
import os

# This is only imported to fix access to fcurves in the process_action function.
if bpy.app.version >= (5, 0, 0):
    from bpy_extras import anim_utils

settings = None


def get_action_fcurves(id_data, action):
    if bpy.app.version < (5, 0, 0):
        return list(action.fcurves)
    anim_data = id_data.animation_data
    slot = getattr(anim_data, "action_slot", None) if anim_data is not None else None
    slots = [slot] if slot is not None else list(action.slots)
    curves = []
    for slot in slots:
        channelbag = anim_utils.action_get_channelbag_for_slot(action, slot)
        if channelbag is not None:
            curves.extend(channelbag.fcurves)
    return curves


class NitroTXPInfo:
    def __init__(self):
        self.frame_size = 0

    def set_frame_size(self, size):
        if size > self.frame_size:
            self.frame_size = size


class NitroTXPImagePalette:
    def __init__(self):
        self.images = []
        self.palettes = []

    def find_image(self, img):
        for i in range(len(self.images)):
            if self.images[i] == img:
                return i
        self.images.append(img)
        return len(self.images)-1

    def find_palette(self, plt):
        for i in range(len(self.palettes)):
            if self.palettes[i] == plt:
                return i
        self.palettes.append(plt)
        return len(self.palettes)-1

    def find_texture_palette(self, tex):
        name = getattr(tex, 'palette_name', None)
        if name:
            return self.find_palette(name)
        return 0 if self.palettes else -1


def pattern_texture(model, material, ref):
    if ref.image is None:
        raise ValueError(
            f"The material '{material.name}' has an empty entry in its "
            "texture pattern list. Pick an image for it, or remove it."
        )
    return model.find_texture(nitro_texture_path(ref.image, material.name))


class NitroTXPData:
    def __init__(self):
        self.frame_ids = []
        self.image_ids = []
        self.palette_ids = []

    def find_plt_img_frm(self, palettes, images, frames):
        """
        Entry other than the object :list of frames, list of images and
        list of palettes, all of the same length.
        role : finds an id in self.frame_ids, self.palette_ids and
        self.image_ids where the corresponding input list is equal
        to a portion of the former list starting at the id, if its
        not found it adds the input lists to their corresponding
        list and returns the next id after the last id before the addition.
        """

        for i in range(len(self.frame_ids)):  # same len for all elem tbh
            if (self.frame_ids[i:i+len(frames)] == frames
                and self.palette_ids[i:i+len(palettes)] == palettes
                    and self.image_ids[i:i+len(images)] == images):
                return i

        retval = len(self.palette_ids)
        self.frame_ids += frames
        self.image_ids += images
        self.palette_ids += palettes
        return retval


class NitroTXP:
    def __init__(self):
        self.info = NitroTXPInfo()
        self.imgPlt = NitroTXPImagePalette()
        self.data = NitroTXPData()
        self.pattern_anm = {}

    def collect(self, model: NitroModel):
        materials = model.materials

        for material in materials:
            bld_material = bpy.data.materials[material.blender_index]
            if len(bld_material.nns_texframe_reference) < 2:
                continue

            self.set_images(bld_material, model)

            has_action = (
                bld_material.animation_data is not None
                and bld_material.animation_data.action is not None
            )

            if has_action:
                action = bld_material.animation_data.action
                self.info.set_frame_size(int(action.frame_range[1]) + 1)
                self.set_data(action, bld_material, model)
            else:
                self.set_static_data(bld_material, model)

    def set_static_data(self, material, model):
        ref = material.nns_texframe_reference[0]
        tex = pattern_texture(model, material, ref)

        id_tex = self.imgPlt.find_image(tex.name)
        id_plt = self.imgPlt.find_texture_palette(tex)

        head = self.data.find_plt_img_frm([id_plt], [id_tex], [0])
        self.pattern_anm[material.name] = [1, head]

    def set_data(self, action, material, model):
        material_imgPattern = []
        material_pltPattern = []
        material_frmPattern = []

        def acquire_from_fcurves(fcurves):
            for curve in fcurves:
                if curve.data_path.count("nns_texframe_reference_index"):
                    prev = float("inf")
                    for frame in range(int(action.frame_range[1]+1)):

                        evaluation = curve.evaluate(frame)
                        if evaluation != prev:
                            prev = evaluation

                            refs = material.nns_texframe_reference
                            id_tex = min(max(int(evaluation), 0), len(refs) - 1)
                            tex_name = pattern_texture(
                                model, material, refs[id_tex])

                            id_tex = self.imgPlt.find_image(tex_name.name)
                            material_imgPattern.append(id_tex)

                            idPlt = self.imgPlt.find_texture_palette(tex_name)
                            material_pltPattern.append(idPlt)

                            material_frmPattern.append(int(frame))

        acquire_from_fcurves(get_action_fcurves(material, action))

        if not material_frmPattern:
            self.set_static_data(material, model)
            return

        head = self.data.find_plt_img_frm(
            material_pltPattern, material_imgPattern, material_frmPattern)
        self.pattern_anm[material.name] = [len(material_frmPattern), head]

    def set_images(self, material, model):

        for ref in material.nns_texframe_reference:

            texName = pattern_texture(model, material, ref)
            self.imgPlt.find_image(texName.name)
            self.imgPlt.find_texture_palette(texName)


def generate_txp_info(itp, info):
    tex_pattern_info = ET.SubElement(itp, 'tex_pattern_info')
    tex_pattern_info.set('frame_size', str(info.frame_size))
    tex_pattern_info.set('tool_start_frame', '0')
    tex_pattern_info.set('tool_end_frame', str(info.frame_size-1))
    tex_pattern_info.set('compress_material', 'off')
    tex_pattern_info.set('material_size', '1 1')


def generate_txp_pattern_list_data(itp, img_plt):

    tex_pattern_LD = ET.SubElement(itp, "tex_pattern_list_data")
    tex_pattern_LD.set('image_size', str(len(img_plt.images)))
    tex_pattern_LD.set('palette_size', str(len(img_plt.palettes)))

    for imgID in range(len(img_plt.images)):
        pattern_image = ET.SubElement(tex_pattern_LD, "image_name")
        pattern_image.set("index", str(imgID))
        pattern_image.set("name", str(img_plt.images[imgID]))

    for pltID in range(len(img_plt.palettes)):
        pattern_image = ET.SubElement(tex_pattern_LD, "palette_name")
        pattern_image.set("index", str(pltID))
        pattern_image.set("name", str(img_plt.palettes[pltID]))


def generate_txp_pattern_data(itp, data):
    tex_pattern_data = ET.SubElement(itp, "tex_pattern_data")

    frame_idx = ET.SubElement(tex_pattern_data, "frame_idx")
    frame_idx.set("size", str(len(data.frame_ids)))
    frame_idx.text = ' '.join([str(x) for x in data.frame_ids])

    image_idx = ET.SubElement(tex_pattern_data, "image_idx")
    image_idx.set("size", str(len(data.image_ids)))
    image_idx.text = ' '.join([str(x) for x in data.image_ids])

    palette_idx = ET.SubElement(tex_pattern_data, "palette_idx")
    palette_idx.set("size", str(len(data.palette_ids)))
    palette_idx.text = ' '.join([str(x) for x in data.palette_ids])


def generate_txp_anm_array(itp, anm):
    tex_pattern_anm_array = ET.SubElement(itp, "tex_pattern_anm_array")
    tex_pattern_anm_array.set("size", str(len(anm)))

    # Previously this rebuilt list(anm.keys()) on every loop iteration just to index into it once, O(n^2) for no reason. A single enumerate() over the dict gives the same (index, name) pairs in the same order.
    for keyID, name in enumerate(anm.keys()):
        tex_pattern_anm = ET.SubElement(
            tex_pattern_anm_array, "tex_pattern_anm")
        tex_pattern_anm.set("index", str(keyID))
        tex_pattern_anm.set("material_name", name)
        tex_pattern_anm.set("data_size", str(anm[name][0]))
        tex_pattern_anm.set("data_head", str(anm[name][1]))


def generate_body(itp, model: NitroModel, export_settings):
    global settings
    settings = export_settings

    txp = NitroTXP()
    txp.collect(model)

    generate_txp_info(itp, txp.info)
    generate_txp_pattern_list_data(itp, txp.imgPlt)
    generate_txp_pattern_data(itp, txp.data)
    generate_txp_anm_array(itp, txp.pattern_anm)
