"""Head avatar model for the emulation pipeline."""

import numpy as np

import io

import torch
from torch import nn
import torch.nn.functional as F

from pytorch3d.io import load_obj

from emulation.core.avatar.flame import FLAME
from emulation.core.gaussian_renderer import render
from emulation.core.utils.cam_utils import Camera
from emulation.core.utils.general_utils import (
    Pytorch3dRasterizer,
    Embedder,
    load_binary_pickle,
    a_in_b_torch,
    face_vertices_gen,
    quatProduct_batch,
    inverse_sigmoid
)
from simple_knn._C import distCUDA2


class PeerAvatarState(nn.Module):
    """Personalized network and Gaussian state for one peer.

    Shared FLAME and UV resources remain owned by :class:`HeadAvatar`.
    ``deform_net`` must be newly created for each peer.
    """

    def __init__(
        self,
        deform_net: nn.Module,
        scaling_base: torch.Tensor,
        rotation_base: torch.Tensor,
        opacity: torch.Tensor,
        shs: torch.Tensor,
    ) -> None:
        super().__init__()
        self.deform_net = deform_net
        self.scaling_base = nn.Parameter(scaling_base.detach().clone())
        self.rotation_base = nn.Parameter(rotation_base.detach().clone())
        self.opacity = nn.Parameter(opacity.detach().clone())
        self.shs = nn.Parameter(shs.detach().clone())


class HeadAvatar(nn.Module):
    """Head avatar model for the emulation pipeline."""

    def setup_functions(self):
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log
        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid
        self.rotation_activation = torch.nn.functional.normalize
        self.rgb_activation = torch.sigmoid

    def __init__(self, cfg, device="cuda", mode="rendering", peer_id=None):
        super().__init__()

        self.cfg = cfg
        self.flame_cfg = cfg.flame
        self.device = device
        self.mode = mode
        self.renderer = None
        self.peer_states = nn.ModuleDict()

        self.num_betas = self.flame_cfg.shape_params
        self.num_expr = self.flame_cfg.expression_params
        self.uv_size = self.flame_cfg.uv_size

        self.flame_model = FLAME(self.flame_cfg).to(self.device)

        self.setup_functions()
        self.init_uv()
        if self.mode == "personalization":
            self.init_gs(peer_id)
            self.training_setup(peer_id)

        self.bg_color = torch.FloatTensor([[1.0, 1.0, 1.0]]).to(self.device)

    ##################################
    # FLAME related functions
    ##################################

    def get_zero_params(self):
        zero_param = {
            'betas': torch.zeros(1, self.num_betas, device=self.device),
            'expr': torch.zeros(1, self.num_expr, device=self.device),
            'global_orient': torch.zeros(1, 3, device=self.device),
            'jaw_pose': torch.zeros(1, 3, device=self.device),
            'neck_pose': torch.zeros(1, 3, device=self.device),
            'eye_pose': torch.zeros(1, 6, device=self.device),
            'trans': torch.zeros(1, 3, device=self.device),
        }

        return zero_param

    def forward_flame(self, param):
        pose_params = torch.cat([param['global_orient'], param['jaw_pose']], dim=1)
        verts, _, _ = self.flame_model(
            shape_params=param['betas'],
            expression_params=param['expr'],
            pose_params=pose_params,
            neck_pose=param['neck_pose'],
            eye_pose=param['eye_pose'],
            transl=param['trans']
        )

        final_verts = verts
        return final_verts

    ##################################
    # FLAME UV related functions
    ##################################

    def init_uv(self):
        # UV Space Init 1
        # _, faces, aux = load_obj('flame/model/head_template_mesh.obj', load_textures=False)
        _, faces, aux = load_obj(self.flame_cfg.flame_mesh_path, load_textures=False) # Flame mesh with inner mouth
        uv_coords = aux.verts_uvs[None, ...]
        uv_coords = uv_coords * 2 - 1
        uv_coords[..., 1] = - uv_coords[..., 1]
        self.uvcoords = torch.cat([uv_coords, uv_coords[:, :, 0:1] * 0. + 1.], -1).to(self.device)
        self.uvfaces = faces.textures_idx[None, ...].to(self.device)
        self.tri_faces = faces.verts_idx[None, ...].to(self.device)

        # positional encoding
        self.pts_freq = 8
        self.pts_embedder = Embedder(self.pts_freq)
        self.uv_rasterizer = Pytorch3dRasterizer(self.uv_size)

        self.flame_mask_dic = load_binary_pickle(self.flame_cfg.flame_mask_path) 
        boundary_id = self.flame_mask_dic['boundary']
        full_id = np.array(range(5023)).astype(int)
        # neckhead_id_list = list(set(full_id)-set(boundary_id))
        neckhead_id_list = list(set(full_id))
        self.neckhead_id_list = neckhead_id_list
        self.neckhead_id_tensor = torch.tensor(self.neckhead_id_list, dtype=torch.int64).to(self.device)

        # UV Space Init 2
        batch_size = 1
        geometry = self.forward_flame(self.get_zero_params())

        face_vertices_shape = face_vertices_gen(geometry, self.tri_faces.expand(batch_size, -1, -1))
        rast_out, pix_to_face, bary_coords = self.uv_rasterizer(self.uvcoords.expand(batch_size, -1, -1),
                                         self.uvfaces.expand(batch_size, -1, -1),
                                         face_vertices_shape)
        self.pix_to_face_ori = pix_to_face
        self.bary_coords = bary_coords
        self.uv_face_gather_idx = self.pix_to_face_ori.reshape(-1, 1, 1).expand(-1, 3, 3)

        uvmask = rast_out[:, -1].unsqueeze(1)
        uvmask_flaten = uvmask[0].view(uvmask.shape[1], -1).permute(1, 0).squeeze(1) # batch=1
        self.uvmask_flaten_idx = (uvmask_flaten[:]>0)

        pix_to_face_flaten = pix_to_face[0].clone().view(-1) # batch=1
        self.pix_to_face = pix_to_face_flaten[self.uvmask_flaten_idx] # pix to face idx
        self.pix_to_v_idx = self.tri_faces[0, self.pix_to_face, :] # pix to vert idx

        uv_vertices_shape = rast_out[:, :3]
        uv_vertices_shape_flaten = uv_vertices_shape[0].view(uv_vertices_shape.shape[1], -1).permute(1, 0) # batch=1       
        uv_vertices_shape = uv_vertices_shape_flaten[self.uvmask_flaten_idx].unsqueeze(0)

        self.uv_vertices_shape = uv_vertices_shape # for cano init
        self.uv_vertices_shape_embeded = self.pts_embedder(uv_vertices_shape)
        self.v_num = self.uv_vertices_shape_embeded.shape[1]

        self.uv_head_idx = (
            a_in_b_torch(self.pix_to_v_idx[:,0], self.neckhead_id_tensor)
            & a_in_b_torch(self.pix_to_v_idx[:,1], self.neckhead_id_tensor)
            & a_in_b_torch(self.pix_to_v_idx[:,2], self.neckhead_id_tensor)
        )

    def get_uv(self, param):
        # batch_size = self.betas.shape[0]
        batch_size = param['expr'].shape[0]
        geometry = self.forward_flame(param)

        face_vertices = face_vertices_gen(geometry, self.tri_faces.expand(batch_size, -1, -1))

        D = face_vertices.shape[-1] # 3
        attributes = face_vertices.reshape(-1, 3, D)
        N, H, W, K, _ = self.bary_coords.shape
        pixel_face_vals = attributes.gather(0, self.uv_face_gather_idx).view(N, H, W, K, 3, D)
        pixel_vals = (self.bary_coords[..., None] * pixel_face_vals).sum(dim=-2)
        uv_vertices = pixel_vals[:, :, :, 0].permute(0, 3, 1, 2)

        return uv_vertices
    
    def map_to_flat(self, map_2d):
        batch, ch, h, w = map_2d.shape

        flat_all = map_2d.view(batch, ch, -1).permute(0, 2, 1)

        valid = flat_all[:, self.uvmask_flaten_idx, :]
        final = valid[:, self.uv_head_idx, :]

        return final
    
    def flat_to_map(self, data_1d, channels, default_val=0.0):
        if data_1d.ndim == 3: 
            data_1d = data_1d[0] # [1, N, C] -> [N, C]
        
        H, W = self.uv_size, self.uv_size
        device = self.device

        canvas_flat = torch.full((1, H * W, channels), default_val, device=device)

        all_valid_indices = torch.nonzero(self.uvmask_flaten_idx, as_tuple=True)[0]
        valid_pixel_indices = all_valid_indices[self.uv_head_idx]
        canvas_flat[:, valid_pixel_indices, :] = data_1d
        map_2d = canvas_flat.view(1, H, W, channels).permute(0, 3, 1, 2)
        
        return map_2d

    ##################################
    # Deform Network related functions
    ##################################

    def create_deform_net(self):
        num_feat = self.num_expr + 3 + 6 # num_expr + jaw + eye
        return MLP(
            input_dim=self.pts_embedder.dim_embeded+num_feat,
            output_dim=10,
            hidden_dim=256,
            hidden_layers=6
        ).to(self.device)

    def infer_networks(self, peer_id, param):
        state = self.peer_states[peer_id]
        expr_code = param['expr'].detach() # 50
        jaw_pose = param['jaw_pose'].detach() # 3
        eyes_pose = param['eye_pose'].detach() # 6
        condition = torch.cat((expr_code, jaw_pose, eyes_pose), dim=1)

        # MLP
        condition = condition.unsqueeze(1).expand(-1, self.v_num, -1)
        uv_vertices_shape_embeded_condition = torch.cat((self.uv_vertices_shape_embeded, condition), dim=2)
        deforms = state.deform_net(uv_vertices_shape_embeded_condition)
        deforms = torch.tanh(deforms)
        uv_vertices_deforms = deforms[..., :3]
        rot_delta_0 = deforms[..., 3:7]
        rot_delta_r = torch.exp(rot_delta_0[..., 0]).unsqueeze(-1)
        rot_delta_v = rot_delta_0[..., 1:]
        rot_delta = torch.cat((rot_delta_r, rot_delta_v), dim=-1)
        scale_coef = deforms[..., 7:]
        scale_coef = torch.exp(scale_coef)

        return uv_vertices_deforms, rot_delta, scale_coef

    ##################################
    # 3DGS related functions
    ##################################

    def init_gs(self, peer_id):
        zero_params = self.get_zero_params()
        verts_uv = self.get_uv(zero_params)
        xyz_base = self.map_to_flat(verts_uv)

        # register gaussian attributes
        # Scaling
        dist2 = torch.clamp_min(distCUDA2(xyz_base[0]), 0.0000001)
        scaling_base = torch.log(torch.sqrt(dist2))[...,None].repeat(1, 3)

        # Rotation
        rotation_base = torch.zeros((xyz_base.shape[1], 4), device=self.device)
        rotation_base[:, 0] = 1 

        # Opacity
        opacity = inverse_sigmoid(torch.ones((xyz_base.shape[1], 1), dtype=torch.float, device=self.device))

        # SHS
        shs = torch.zeros((xyz_base.shape[1], 3), device=self.device)

        state = PeerAvatarState(
            self.create_deform_net(),
            scaling_base,
            rotation_base,
            opacity,
            shs,
        )
        self.register_peer_state(peer_id, state)

        print('Gaussian Initialized')
        return state

    def get_xyz(self, param):
        xyz_2d = self.get_uv(param)
        xyz_final = self.map_to_flat(xyz_2d)

        return xyz_final

    def get_gs_with_net(self, peer_id, flame_param):
        state = self.peer_states[peer_id]
        xyz_delta, rot_delta, scale_coeff = self.infer_networks(peer_id, flame_param)

        _xyz = self.get_xyz(flame_param)
        _xyz = _xyz + xyz_delta # (1, N_v, 3)
        _rotation = quatProduct_batch(state.rotation_base, rot_delta[0])
        _scaling = state.scaling_base * scale_coeff[0]

        gs_model = GaussianModel(
            xyz = _xyz[0],
            opacity = self.opacity_activation(state.opacity),
            rotation = self.rotation_activation(_rotation),
            scaling = self.scaling_activation(_scaling),
            shs = self.rgb_activation(state.shs),
            use_rgb=True
        )
        return gs_model

    ##################################
    # Render related functions
    ##################################

    def deform(self, peer_id, params):
        flame_param = params['flame']
        return self.get_gs_with_net(peer_id, flame_param)

    def render_gaussians(self, peer_id, params, gs):
        cam_param = params['cam']
        cam = Camera.from_cam_param(cam_param)
        return render(cam, gs, self.bg_color)

    def render(self, peer_id, params):
        gs = self.deform(peer_id, params)
        out = self.render_gaussians(peer_id, params, gs)

        # img = output_2_cv2(out['rgb'])
        # cv2.imwrite(f'test.png', img)

        return out

    ##################################
    # Load/Save related functions
    ##################################

    def register_peer_state(self, peer_id, state):
        """Register a peer-specific avatar state on this avatar's device."""
        self.peer_states[peer_id] = state.to(self.device)

    def export_peer_state(self, peer_id):
        """Serialize one rendering-state snapshot for process transfer."""
        state = self.peer_states[peer_id]
        payload = {
            "gs": {
                "scaling_base": state.scaling_base.detach().cpu(),
                "rotation_base": state.rotation_base.detach().cpu(),
                "opacity": state.opacity.detach().cpu(),
                "shs": state.shs.detach().cpu(),
            },
            "deformNet": state.deform_net.state_dict(),
        }
        buffer = io.BytesIO()
        torch.save(payload, buffer)
        return buffer.getvalue()

    def import_peer_state(self, peer_id, peer_state_bytes):
        """Load a rendering snapshot directly onto this avatar's device."""
        peer_state = torch.load(
            io.BytesIO(peer_state_bytes),
            map_location=self.device,
            weights_only=True,
        )
        gs = {
            name: torch.as_tensor(value)
            for name, value in peer_state["gs"].items()
        }
        deform_net_state = {
            name: torch.as_tensor(value)
            for name, value in peer_state["deformNet"].items()
        }
        if peer_id not in self.peer_states:
            self.register_peer_state(
                peer_id,
                PeerAvatarState(
                    self.create_deform_net(),
                    gs["scaling_base"],
                    gs["rotation_base"],
                    gs["opacity"],
                    gs["shs"],
                ),
            )
        state = self.peer_states[peer_id]
        with torch.no_grad():
            state.scaling_base.copy_(gs["scaling_base"].to(self.device))
            state.rotation_base.copy_(gs["rotation_base"].to(self.device))
            state.opacity.copy_(gs["opacity"].to(self.device))
            state.shs.copy_(gs["shs"].to(self.device))
        state.deform_net.load_state_dict(deform_net_state)
        return peer_state

    def export_personalization_state(self, peer_id, training_iteration):
        """Serialize model weights and iteration, excluding optimizer state."""
        # if not hasattr(self, "optimizer") or not hasattr(self, "deform_optimizer"):
        #     raise RuntimeError("training_setup must run before exporting personalization state")

        state = self.peer_states[peer_id]
        payload = {
            "gs": {
                "scaling_base": state.scaling_base.detach().cpu(),
                "rotation_base": state.rotation_base.detach().cpu(),
                "opacity": state.opacity.detach().cpu(),
                "shs": state.shs.detach().cpu(),
            },
            "deformNet": state.deform_net.state_dict(),
        }
        # payload["optimizer"] = self.optimizer.state_dict()
        # payload["deform_optimizer"] = self.deform_optimizer.state_dict()
        payload["training_iteration"] = training_iteration
        buffer = io.BytesIO()
        torch.save(payload, buffer)
        return buffer.getvalue()

    def import_personalization_state(self, peer_id, payload_bytes):
        """Restore weights and iteration with fresh optimizers for this owner."""
        payload = self.import_peer_state(peer_id, payload_bytes)
        # if not hasattr(self, "optimizer") or not hasattr(self, "deform_optimizer"):
        #     self.training_setup(peer_id)
        # self.optimizer.load_state_dict(payload["optimizer"])
        # self.deform_optimizer.load_state_dict(payload["deform_optimizer"])
        self.training_setup(peer_id)
        return payload["training_iteration"]

    ##################################
    # Training related functions
    ##################################

    def training_setup(self, peer_id):
        state = self.peer_states[peer_id]
        config = self.cfg.personalization

        l = [
            {'params': [state.shs], 'lr': config.shs_lr, "name": "_shs"},
            {'params': [state.scaling_base], 'lr': config.scaling_lr, "name": "_scaling"},
            {'params': [state.rotation_base], 'lr': config.rotation_lr, "name": "_rotation"},
            {'params': [state.opacity], 'lr': config.opacity_lr, "name": "_opacity"},
        ]

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        self.optimizer.zero_grad(set_to_none=True)

        # Deform model
        params_group = [
            {'params': state.deform_net.parameters(), 'lr': config.deform_lr},
        ]
        self.deform_optimizer = torch.optim.Adam(params_group, betas=(0.9, 0.999))
        self.deform_optimizer.zero_grad(set_to_none=True)


class GaussianModel:
    def __init__(self, xyz, opacity, rotation, scaling, shs, use_rgb=False):
        self.xyz = xyz
        self.opacity = opacity
        self.rotation = rotation
        self.scaling = scaling
        self.shs = shs

        self.use_rgb = use_rgb
        self.active_sh_degree = 3

class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=256, hidden_layers=8):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.hidden_layers = hidden_layers
        self.input_dim = input_dim
        self.output_dim = output_dim

        self.fcs = nn.ModuleList(
            [nn.Linear(input_dim, hidden_dim)] + [nn.Linear(hidden_dim, hidden_dim) for i in range(hidden_layers-1)]
        )
        self.output_linear = nn.Linear(hidden_dim, output_dim)

    def forward(self, input):
        # input: B,V,d
        batch_size, N_v, input_dim = input.shape
        input_ori = input.reshape(batch_size*N_v, -1)
        h = input_ori
        for i, l in enumerate(self.fcs):
            h = self.fcs[i](h)
            h = F.relu(h)
        output = self.output_linear(h)
        output = output.reshape(batch_size, N_v, -1)

        return output
