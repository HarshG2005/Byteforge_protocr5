import numpy as np

class VoxelMapper:
    """
    Accumulates 3D points from depth images to reconstruct the environment.
    """
    def __init__(self, fov=90, width=80, height=60, max_points=10000):
        self.width = width
        self.height = height
        self.fov = fov
        self.max_points = max_points
        self.points = [] # List of [x, y, z] lists
        self.colors = [] # List of [r, g, b] lists
        
        # Precompute camera intrinsics (simplified)
        self.focal_length = (self.width / 2) / np.tan(np.deg2rad(self.fov / 2))
        
        # Grid of pixel coordinates
        self.xx, self.yy = np.meshgrid(np.arange(self.width), np.arange(self.height))
        
    def add_frame(self, depth_img, rgb_img, agent_pos, agent_dir):
        """
        Project depth image to 3D world coordinates and add to map.
        
        Args:
            depth_img: 2D numpy array (H, W) with depth values
            rgb_img: 2D numpy array (H, W, 3) with RGB values
            agent_pos: [x, y, z] camera position
            agent_dir: float, camera rotation angle in radians (around Y axis)
        """
        # Resize inputs if they don't match init size (MiniWorld gives varied sizes)
        # Assuming input is correct or handled before calling
        
        # Filter infinite depth (sky)
        valid_mask = (depth_img < 100) & (depth_img > 0.1)
        
        # Randomly sample points to keep performance high (e.g. 100 points per frame)
        # Full dense reconstruction is too slow for Python loop
        n_samples = 200
        flat_indices = np.flatnonzero(valid_mask)
        if len(flat_indices) > n_samples:
            sampled_indices = np.random.choice(flat_indices, n_samples, replace=False)
        else:
            sampled_indices = flat_indices
            
        if len(sampled_indices) == 0:
            return

        # Get pixel coordinates
        v_coords, u_coords = np.unravel_index(sampled_indices, depth_img.shape)
        
        # Get depth and color
        z_vals = depth_img[v_coords, u_coords]
        colors = rgb_img[v_coords, u_coords]
        
        # Project to Camera Space
        # x = (u - cx) * z / fx
        # y = (v - cy) * z / fy (but MiniWorld Y is UP, Z is forward)
        # Actually MiniWorld coordinate system: X right, Y up, Z forward (OpenGL style?)
        # Let's assume standard pinhole:
        # x_cam = (u - cx) * depth / fx
        # y_cam = -(v - cy) * depth / fy (invert Y for image coords)
        # z_cam = -depth (forward is -Z in OpenGL, but let's check MiniWorld)
        
        cx, cy = self.width / 2, self.height / 2
        
        x_cam = (u_coords - cx) * z_vals / self.focal_length
        y_cam = -(v_coords - cy) * z_vals / self.focal_length # Invert Y (image top is 0)
        # MiniWorld uses Y-up. The camera is looking roughly horizontal.
        # Let's assume z_val is distance.
        # In Camera frame: Z is forward.
        z_cam = -z_vals # Forward
        
        # Rotate to World Space
        # agent_dir is rotation around Y axis.
        # R = [ cos -sin]
        #     [ sin  cos]
        theta = agent_dir # + np.pi # Adjustment might be needed
        
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        
        # Rotate X and Z
        # x_world = x_cam * cos - z_cam * sin
        # z_world = x_cam * sin + z_cam * cos
        x_rot = x_cam * cos_t - z_cam * sin_t
        z_rot = x_cam * sin_t + z_cam * cos_t
        y_rot = y_cam 
        
        # Translate
        x_world = x_rot + agent_pos[0]
        y_world = y_rot + agent_pos[1]
        z_world = z_rot + agent_pos[2]
        
        # Append to points
        new_points = np.stack([x_world, y_world, z_world], axis=1)
        
        self.points.extend(new_points.tolist())
        self.colors.extend(colors.tolist())
        
        # Downsample if too large
        if len(self.points) > self.max_points:
            # Random drop
            keep_indices = np.random.choice(len(self.points), self.max_points, replace=False)
            self.points = [self.points[i] for i in keep_indices]
            self.colors = [self.colors[i] for i in keep_indices]
            
    def get_point_cloud(self):
        return {
            "points": self.points,
            "colors": self.colors
        }
