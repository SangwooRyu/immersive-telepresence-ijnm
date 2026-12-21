
import torch
from torch import nn

import numpy as np
import matplotlib.pyplot as plt

from pytorch3d.io import load_obj
from pytorch3d.structures import Meshes
from pytorch3d.renderer import (
    RasterizationSettings,
    MeshRenderer,
    PerspectiveCameras,
    MeshRasterizer,
    SoftPhongShader,
    PointLights,
    TexturesVertex,
    TexturesUV
)

class FLAMERenderer(nn.Module):
    def __init__(self, flame_config, device='cuda', batch_size=8, image_size=256):
        super().__init__()
        
        self.flame_config = flame_config
        self.device = device
        self.batch_size = batch_size

        _, faces, aux = load_obj(flame_config.flame_mesh_path, load_textures=False)

        faces_idx = faces.verts_idx.to(device) # (F, 3)
        verts_uvs = aux.verts_uvs.to(device) # (V_uv, 2)
        faces_uvs = faces.textures_idx.to(device) # (F, 3)

        self.register_buffer('faces_cached', faces_idx.unsqueeze(0))         # (1, F, 3)
        self.register_buffer('verts_uvs_cached', verts_uvs.unsqueeze(0))     # (1, V_uv, 2)
        self.register_buffer('faces_uvs_cached', faces_uvs.unsqueeze(0))     # (1, F, 3)

        self.cameras = PerspectiveCameras(
            device=device,
            R=torch.eye(3, device=device).unsqueeze(0),
            T=torch.zeros(1, 3, device=device),
            focal_length=torch.tensor([[2000.0, 2000.0]], device=device),
            principal_point=torch.tensor([[128.0, 128.0]], device=device),
            image_size=torch.tensor([[256, 256]], device=device),
            in_ndc=False 
        )

        self.lights = PointLights(
            device=device, 
            location=[[0.0, 0.0, 0.0]], 
            diffuse_color=[[0.5, 0.5, 0.5]],
            specular_color=[[0.0, 0.0, 0.0]],
            ambient_color=[[0.5, 0.5, 0.5]]
        )

        raster_settings = RasterizationSettings(
            image_size=image_size, 
            blur_radius=0.0, 
            faces_per_pixel=1
        )

        self.renderer = MeshRenderer(
            rasterizer=MeshRasterizer(cameras=self.cameras, raster_settings=raster_settings),
            shader=SoftPhongShader(device=device, cameras=self.cameras, lights=self.lights)
        )

    def update_camera_batch(self, c2ws, intrs):
        """
        c2ws: (B, 4, 4) - Stacked Camera to World matrices
        intrs: (B, 3, 3) - Stacked Intrinsics
        """

        B = c2ws.shape[0]
        self.cameras._N = B

        w2c = torch.inverse(c2ws)
        R = w2c[:, :3, :3] # (B, 3, 3)
        T = w2c[:, :3, 3]  # (B, 3)

        # OpenCV -> PyTorch3D
        R_py3d = R.clone()
        T_py3d = T.clone()

        R_py3d[:, 0, :] *= -1
        R_py3d[:, 1, :] *= -1
        T_py3d[:, 0] *= -1
        T_py3d[:, 1] *= -1

        # (B, 3, 3) -> (B, 3, 3) transpose
        R_py3d = R_py3d.permute(0, 2, 1)

        fx = intrs[:, 0, 0] # (B,)
        fy = intrs[:, 1, 1]
        cx = intrs[:, 0, 2]
        cy = intrs[:, 1, 2]

        W = int(cx[0].item() * 2)
        H = int(cy[0].item() * 2)

        self.cameras.R = R_py3d
        self.cameras.T = T_py3d # (B, 3)
        self.cameras.focal_length = torch.stack([fx, fy], dim=1) # (B, 2)
        self.cameras.principal_point = torch.stack([cx, cy], dim=1) # (B, 2)
        self.cameras.image_size = torch.tensor([[H, W]], device=self.device).expand(B, -1) # Image Size: (B, 2)

        self.lights.location = self.cameras.get_camera_center()

    def update_camera_single(self, cam):
        c2w = cam['render_c2ws'][0, 0].to(self.device)
        intrinsics = cam['render_intrs'][0, 0].to(self.device)

        w2c = torch.inverse(c2w)
        R = w2c[:3, :3] # (3, 3)
        T = w2c[:3, 3]  # (3,)

        # OpenCV -> PyTorch3D
        # OpenCV: Right, Down, Forward (+X, +Y, +Z)
        # PyTorch3D: Left, Up, Forward (-X, -Y, +Z)
        R_py3d = R.clone()
        T_py3d = T.clone()

        R_py3d[0, :] *= -1
        R_py3d[1, :] *= -1
        T_py3d[0] *= -1
        T_py3d[1] *= -1

        R_py3d = R_py3d.t().unsqueeze(0) # (1, 3, 3)
        T_py3d = T_py3d.unsqueeze(0)     # (1, 3)

        fx, fy = intrinsics[0, 0], intrinsics[1, 1]
        cx, cy = intrinsics[0, 2], intrinsics[1, 2]

        H = int(cy.item() * 2)
        W = int(cx.item() * 2)

        self.cameras.R = R_py3d
        self.cameras.T = T_py3d
        self.cameras.focal_length = torch.tensor([[fx, fy]], device=self.device)
        self.cameras.principal_point = torch.tensor([[cx, cy]], device=self.device)
        self.cameras.image_size = torch.tensor([[H, W]], device=self.device)

        self.lights.location = self.cameras.get_camera_center()

    def forward(self, vertices, tex): 
        # tex: [1, 3, 128, 128]
        batch_size = tex.shape[0]

        verts_expanded = vertices.expand(batch_size, -1, -1)
        tex_permuted = tex.permute(0, 2, 3, 1)

        textures = TexturesUV(
            maps=tex_permuted,
            faces_uvs=self.faces_uvs_cached.expand(batch_size, -1, -1),
            verts_uvs=self.verts_uvs_cached.expand(batch_size, -1, -1)
        )

        meshes = Meshes(
            verts=verts_expanded,
            faces=self.faces_cached.expand(batch_size, -1, -1),
            textures=textures
        )
        rendered_images = self.renderer(meshes)

        # RGB: (1, H, W, 3), Alpha: (1, H, W, 1)
        return rendered_images[..., :3], rendered_images[..., 3:]

def get_pytorch3d_cam(cam, device):
    """
    3DGS(OpenCV/Colmap) C2W to PyTorch3D camera
    """
    c2w = cam['render_c2ws'][0, 0].to(device)
    intrinsics = cam['render_intrs'][0, 0].to(device)

    # 1. World-to-Camera (w2c): Inverse of c2w
    w2c = torch.inverse(c2w)
    R = w2c[:3, :3] # Rotation
    T = w2c[:3, 3]  # Translation

    # 2. Cooridnate change (OpenCV -> PyTorch3D)
    # OpenCV: Right, Down, Forward (+X, +Y, +Z)
    # PyTorch3D: Left, Up, Forward (-X, -Y, +Z)
    
    R_py3d = R.clone()
    T_py3d = T.clone()

    # R_py3d[:, 0] *= -1 # Flip X axis
    # R_py3d[:, 1] *= -1 # Flip Y axis
    R_py3d[0, :] *= -1 # Flip X axis (Row 0)
    R_py3d[1, :] *= -1 # Flip Y axis (Row 1)
    T_py3d[0] *= -1    # Flip X translation
    T_py3d[1] *= -1    # Flip Y translation

    # 3. Shape (Batch Dimension & R Transpose)
    # PyTorch3D R is (World @ R) (Need transpose)
    R_py3d = R_py3d.t().unsqueeze(0)
    # R_py3d = R_py3d.unsqueeze(0).permute(0, 2, 1) # [1, 3, 3]
    T_py3d = T_py3d.unsqueeze(0)                  # [1, 3]

    # 4. Intrinsic
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]

    W = int(cx.item() * 2)
    H = int(cy.item() * 2)

    # 5. Camera
    cameras = PerspectiveCameras(
        device=device,
        R=R_py3d,
        T=T_py3d,
        focal_length=torch.tensor([[fx, fy]], device=device),
        principal_point=torch.tensor([[cx, cy]], device=device),
        image_size=torch.tensor([[H, W]], device=device),
        in_ndc=False
    )
    return cameras


def render_and_save(meshes, cameras, output_path="vis_mesh.png", image_size=512):
    """
    PyTorch3D Mesh 객체와 Camera 객체를 받아 렌더링하고 이미지를 저장합니다.
    """
    device = meshes.device

    # ==============================================================================
    # 1. [중요] 텍스처가 없는 경우 임의의 색상 입히기
    # ==============================================================================
    # 제공된 코드처럼 verts와 faces로만 만들면 텍스처가 없습니다.
    # 렌더링을 위해 모든 꼭짓점을 흰색으로 칠하는 Vertex Texture를 추가합니다.
    if meshes.textures is None:
        print("Texture not found. Adding default white vertex texture.")
        # 배치 내 첫 번째 메쉬의 꼭짓점 개수만큼 흰색(1,1,1) 생성
        verts_rgb = torch.ones_like(meshes.verts_list()[0])[None] # Shape: [1, V, 3]
        textures = TexturesVertex(verts_features=verts_rgb.to(device))
        
        # 텍스처를 포함한 새로운 Meshes 객체 생성
        meshes_to_render = Meshes(
            verts=meshes.verts_list(),
            faces=meshes.faces_list(),
            textures=textures
        )
    else:
        meshes_to_render = meshes

    # ==============================================================================
    # 2. 렌더링 구성 요소 정의 (조명, 래스터라이저, 셰이더)
    # ==============================================================================
    
    # 2-1. 조명 (Lights) 설정
    # 카메라의 위치나 월드 좌표 기준으로 조명을 배치합니다. 
    # 여기서는 월드 좌표계의 특정 위치에 포인트 라이트를 배치합니다.
    lights = PointLights(device=device, location=[[0.0, 2.0, 3.0]])

    # 2-2. 래스터라이제이션 설정 (Rasterization Settings)
    raster_settings = RasterizationSettings(
        image_size=image_size,  # 출력 이미지 크기 (예: 512x512)
        blur_radius=0.0,        # 시각화용이므로 0.0 (선명하게)
        faces_per_pixel=1,      # 픽셀당 가장 가까운 하나의 면만 렌더링
    )

    # 2-3. 렌더러 (Renderer) 생성
    # Rasterizer: 어떤 픽셀이 어떤 삼각형에 속하는지 계산
    # Shader: 조명, 재질, 텍스처를 바탕으로 픽셀 색상 계산 (Phong Shader 사용)
    renderer = MeshRenderer(
        rasterizer=MeshRasterizer(
            cameras=cameras, 
            raster_settings=raster_settings
        ),
        shader=SoftPhongShader(
            device=device, 
            cameras=cameras,
            lights=lights
        )
    )

    # ==============================================================================
    # 3. 렌더링 실행 및 이미지 후처리
    # ==============================================================================
    
    # 렌더링 실행. 결과 이미지 shape: [Batch, H, W, 4] (RGBA format, 0~1 값)
    images = renderer(meshes_to_render)

    # 첫 번째 배치의 이미지를 가져옴
    image = images[0, ..., :3] # RGBA에서 RGB만 추출 [H, W, 3]
    
    # GPU 텐서를 CPU numpy 배열로 변환
    image_np = image.detach().cpu().numpy()

    # ==============================================================================
    # 4. 이미지 저장
    # ==============================================================================
    # matplotlib를 사용하여 저장 (값 범위가 0~1이어도 알아서 잘 저장해줍니다)
    plt.imsave(output_path, image_np)
    print(f"Successfully saved render image to: {output_path}")

def get_visibility(meshes, cameras, image_size=512):
    """
    Rasterizer를 사용하여 카메라 시점에서 보이는 Face와 Vertex를 찾습니다.
    """
    # 1. Rasterizer 설정 (Depth Test를 위해 faces_per_pixel=1 설정)
    raster_settings = RasterizationSettings(
        image_size=image_size, 
        blur_radius=0.0, 
        faces_per_pixel=1, 
        cull_backfaces=True, # (선택) 뒷면은 아예 렌더링 안 함 (Normal 내적 효과)
    )
    
    rasterizer = MeshRasterizer(cameras=cameras, raster_settings=raster_settings)
    
    # 2. Rasterization (pix_to_face: [N, H, W, 1])
    fragments = rasterizer(meshes)
    pix_to_face = fragments.pix_to_face[..., 0] # [N, H, W]
    
    # 3. Visible Face Indices 추출
    visible_faces = pix_to_face.unique()
    visible_faces = visible_faces[visible_faces != -1] # 배경(-1) 제거
    
    # 4. Visible Vertex Mask 생성
    num_verts = meshes.num_verts_per_mesh()[0]
    visible_verts_mask = torch.zeros(num_verts, device=meshes.device)
    
    # 보이는 Face를 구성하는 Vertex들도 보인다고 가정
    faces_packed = meshes.faces_packed()
    visible_face_indices = faces_packed[visible_faces] # [Visible_F, 3]
    visible_vert_indices = visible_face_indices.view(-1).unique()
    
    visible_verts_mask[visible_vert_indices] = 1.0
    
    # 시각화를 위해 Depth Map도 리턴 (선택)
    # depth_map = fragments.zbuf[..., 0]
    
    return visible_verts_mask, visible_faces #, depth_map

def get_visibility_with_confidence(meshes, cameras, image_size=512, normal_threshold=0.1):
    # 1. 기존 Rasterization 수행 (Visibility 체크)
    raster_settings = RasterizationSettings(
        image_size=image_size, 
        blur_radius=0.0, 
        faces_per_pixel=1, 
        cull_backfaces=True, 
    )
    rasterizer = MeshRasterizer(cameras=cameras, raster_settings=raster_settings)
    fragments = rasterizer(meshes)
    pix_to_face = fragments.pix_to_face[..., 0] # [N, H, W]
    
    # --- Visible Face/Vertex 추출 ---
    visible_faces = pix_to_face.unique()
    visible_faces = visible_faces[visible_faces != -1]
    
    faces_packed = meshes.faces_packed()
    visible_face_indices = faces_packed[visible_faces] # [Visible_F, 3]
    visible_vert_indices = visible_face_indices.view(-1).unique() # [Visible_V]

    # 2. Geometric Confidence 계산 (Normal vs View Direction)
    # 전체 Vertex에 대해 계산 후 Masking
    verts = meshes.verts_packed()
    normals = meshes.verts_normals_packed() # [V, 3] Vertex Normal
    
    # 카메라 위치 (Batch가 1이라고 가정하거나 첫 번째 카메라 사용)
    cam_pos = cameras.get_camera_center() # [N, 3]
    
    # 각 Vertex에서 카메라로 향하는 벡터 (View Vector) 계산
    # Broadcasting을 위해 차원 맞춤 (여기서는 Batch=1 가정, 멀티 배치는 확장 필요)
    view_dirs = cam_pos - verts # [V, 3]
    view_dirs = torch.nn.functional.normalize(view_dirs, p=2, dim=1)
    
    # Normal과 View Vector의 내적 (Cosine Similarity)
    # 결과값 범위: -1.0 (뒤) ~ 1.0 (정면)
    # cull_backfaces=True를 썼으므로 대부분 양수겠지만, 
    # 곡률 때문에 보이는 Face에 속한 Vertex라도 뒤를 볼 수 있음 -> clamp 필요
    dot_prod = (normals * view_dirs).sum(dim=1) # [V]
    
    # 3. Confidence Weight 생성
    # 내적값이 normal_threshold보다 작으면(너무 측면이면) 0으로 처리하거나 가중치를 낮춤
    geo_confidence = torch.clamp(dot_prod, min=0.0)
    
    # (선택) Hard Thresholding: 특정 각도 이상은 아예 무시
    # geo_confidence[geo_confidence < normal_threshold] = 0.0
    
    # (선택) Weighting
    # Front: pow
    # Flat: sqrt
    # Balance: 둘 다 주석처리해서 linear
    # Threshold: calculate_confidence_with_threshold 함수 사용
    # geo_confidence = torch.pow(geo_confidence, 2)
    # geo_confidence = torch.sqrt(geo_confidence)
    geo_confidence = calculate_confidence_with_threshold(geo_confidence)

    # 4. 최종 Mask 생성
    # Rasterizer에서 보이지 않는 Vertex는 Confidence 0 처리
    final_confidence = torch.zeros_like(geo_confidence)
    final_confidence[visible_vert_indices] = geo_confidence[visible_vert_indices]
    # final_confidence[visible_vert_indices] = 1.0

    # Screen mask
    faces_packed = meshes.faces_packed() # [F, 3]
    face_vertex_conf = final_confidence[faces_packed]
    face_confidence = face_vertex_conf.mean(dim=1)
    safe_pix_to_face = pix_to_face.clone()
    safe_pix_to_face[pix_to_face == -1] = 0
    screen_mask = face_confidence[safe_pix_to_face.long()]
    screen_mask[pix_to_face == -1] = 0.0
    screen_mask = screen_mask.unsqueeze(1)

    backface_mask = (dot_prod > -0.1).float()

    return final_confidence, visible_faces, screen_mask, backface_mask

def calculate_confidence_with_threshold(dot_prod, low_thres=0.1, high_thres=0.5):
    score = (dot_prod - low_thres) / (high_thres - low_thres)
    score = torch.clamp(score, 0.0, 1.0)
    final_confidence = score * score * (3 - 2 * score)
    return final_confidence

def visualize_visibility_dot(cameras, verts, vis_vert_mask, image_size=(512, 512)):
    with torch.no_grad():
        # World -> Screen 좌표 변환
        verts_screen = cameras.transform_points_screen(verts, image_size=image_size)
        verts_screen = verts_screen.squeeze(0)[:, :2].cpu().numpy() # [V, 2] (x, y)

        # Mask를 numpy로 변환
        is_visible = vis_vert_mask.cpu().bool().numpy()

        # Plot
        plt.figure(figsize=(5, 5))
        
        # 안 보이는 점 (파란색, 작게) - 뒤에 깔림
        plt.scatter(verts_screen[~is_visible, 0], verts_screen[~is_visible, 1], s=1, c='blue', alpha=0.3, label='Invisible')
        
        # 보이는 점 (빨간색, 크게) - 위에 그림
        plt.scatter(verts_screen[is_visible, 0], verts_screen[is_visible, 1], s=3, c='red', label='Visible')
        
        plt.xlim(0, image_size[1])
        plt.ylim(image_size[0], 0) # Y축 반전 (이미지 좌표계)
        plt.title("Red: Visible / Blue: Invisible")
        plt.legend()
        plt.savefig('vis_visibility.png', dpi=300)