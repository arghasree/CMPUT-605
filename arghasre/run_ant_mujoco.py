"""
Standalone script to run the Ant environment in MuJoCo and save a video.
Uses MuJoCo's built-in Ant model - no XML needed!
"""

import os
# Set environment variable for headless rendering (MUST be before importing mujoco)
os.environ['MUJOCO_GL'] = 'osmesa'  # Use OSMesa for offscreen rendering

import mujoco
import numpy as np
import imageio 

class AntEnv:
    def __init__(self, width=640, height=480, fps=30):
        """renderer already initialized when AntEnv obj is called"""
        self.camera = self.camera_setup()
        self.model = self.get_model()
        self.data = self.get_data(self.model)
        self.renderer = self.render(width=width, height=height) # self.frames initialized in render()
        self.fps = fps

    
    def camera_setup(self):
        # Configure camera to zoom in on the ant
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.distance = 2.0  # Distance from lookat point (smaller = closer zoom)
        camera.lookat[:] = [0, 0, 0.5]  # Point to look at [x, y, z]
        camera.elevation = -20  # Vertical angle (negative = looking down)
        camera.azimuth = 90  # Horizontal rotation
        return camera
    
    def get_model(self):
        # Get the directory where this script is located
        script_dir = os.path.dirname(os.path.abspath(__file__))
        # Go up one level to BodyGen directory, then to assets
        model_path = os.path.join(script_dir, '..', 'assets', 'mujoco_envs', 'ant.xml')
        model_path = os.path.abspath(model_path)  # Normalize the path

        model = mujoco.MjModel.from_xml_path(model_path)
        
        return model
    
    def get_data(self, model):
        data = mujoco.MjData(model)
        return data
    
    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
    
    def render(self, width, height):
        # Create offscreen renderer for headless rendering
        renderer = mujoco.Renderer(self.model, height=height, width=width)
        self.frames=[]

        return renderer
    
    def step(self):
        mujoco.mj_step(self.model, self.data)
    
    def update_scene(self):
        self.renderer.update_scene(self.data, camera=self.camera)
        frame = self.renderer.render()
        self.frames.append(frame)
        
    def save_video_from_frames(self, output_path):
        print(f"\nSaving video to: {output_path}")
        imageio.mimsave(output_path, self.frames, fps=self.fps)
        print(f"Video saved successfully! Total frames: {len(self.frames)}")
        
    def close_renderer(self):
        self.renderer.close()
        


def run_ant_random_steps(
    output_path="ant_random_video.mp4",
    num_steps=300,
    fps=30,
    width=640,
    height=480
):
    """
    Run the ant environment with random actions and save a video.
    
    Args:
        output_path: Output video file path
        num_steps: Number of simulation steps
        fps: Frames per second for the video
        width: Video frame width
        height: Video frame height
    """
    # Load the built-in Ant model from MuJoCo
    print("Loading Ant model from MuJoCo...")
    
    env=AntEnv(width=width, height=height, fps=fps)
    
    # Reset to initial state
    env.reset()

    
    print(f"Running simulation with random actions for {num_steps} steps...")
    print(f"The ant has {env.model.nu} actuators (joints to control)")
    
    for step in range(num_steps):
        # Apply random actions to all actuators
        for i in range(env.model.nu): # model.nu: number of actuators
            env.data.ctrl[i] = np.random.uniform(-1, 1)
        
        # Step the simulation
        env.step()
        
        env.update_scene()
        
        
        # Render every frame
        # if step % max(1, (30 // fps)) == 0 or fps >= 30:
        #     # Update the renderer with custom camera
        #     renderer.update_scene(data, camera=camera)
            
        #     # Render and get the frame
        #     frame = renderer.render()
        #     frames.append(frame)
            
        #     if step % 50 == 0:
        #         print(f"  Step {step}/{num_steps} - Torso height: {data.qpos[2]:.3f}")

    # Close the renderer
    env.close_renderer()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run Ant environment with random actions and save video")
    parser.add_argument("--output", type=str, default="/home/arghasre/scratch/CMPUT 605/BodyGen/arghasre/ant_random_video.mp4",
                        help="Output video file path")
    parser.add_argument("--steps", type=int, default=300,
                        help="Number of simulation steps (default: 300)")
    parser.add_argument("--fps", type=int, default=30,
                        help="Video frames per second")
    parser.add_argument("--width", type=int, default=640,
                        help="Video width")
    parser.add_argument("--height", type=int, default=480,
                        help="Video height")
    
    args = parser.parse_args()
    
    # Run the simulation
    run_ant_random_steps(
        output_path=args.output,
        num_steps=args.steps,
        fps=args.fps,
        width=args.width,
        height=args.height
    )
    
    print("\n✓ Done! You can now view the video:", args.output)