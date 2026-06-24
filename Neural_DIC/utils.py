"""
Utility functions for DIC models
"""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


def visualize_displacement(displacement, save_path=None, scale=1.0):
    """
    Visualize displacement field as vector field
    Args:
        displacement: [2, H, W] or [H, W, 2] displacement field (u, v)
        save_path: Path to save visualization
        scale: Scale factor for vectors
    """
    if isinstance(displacement, torch.Tensor):
        displacement = displacement.detach().cpu().numpy()
    
    if displacement.shape[0] == 2:
        u, v = displacement[0], displacement[1]
    else:
        u, v = displacement[:, :, 0], displacement[:, :, 1]
    
    H, W = u.shape
    
    # Create grid
    x = np.arange(0, W, 10)
    y = np.arange(0, H, 10)
    X, Y = np.meshgrid(x, y)
    
    # Sample displacement at grid points
    U = u[::10, ::10] * scale
    V = v[::10, ::10] * scale
    
    # Plot
    plt.figure(figsize=(10, 10))
    plt.quiver(X, Y, U, V, angles='xy', scale_units='xy', scale=1)
    plt.gca().invert_yaxis()
    plt.title('Displacement Field')
    plt.xlabel('X')
    plt.ylabel('Y')
    
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()
    plt.close()


def visualize_strain(strain, save_path=None, component='all'):
    """
    Visualize strain field
    Args:
        strain: [4, H, W] or [H, W, 4] strain field (e1, e2, gamma, sigma)
        save_path: Path to save visualization
        component: Which component to visualize ('e1', 'e2', 'gamma', 'sigma', 'all')
    """
    if isinstance(strain, torch.Tensor):
        strain = strain.detach().cpu().numpy()
    
    if strain.shape[0] == 4:
        e1, e2, gamma, sigma = strain[0], strain[1], strain[2], strain[3]
    else:
        e1, e2, gamma, sigma = strain[:, :, 0], strain[:, :, 1], strain[:, :, 2], strain[:, :, 3]
    
    if component == 'all':
        fig, axes = plt.subplots(2, 2, figsize=(12, 12))
        axes[0, 0].imshow(e1, cmap='jet')
        axes[0, 0].set_title('e1 (Normal Strain XX)')
        axes[0, 0].axis('off')
        
        axes[0, 1].imshow(e2, cmap='jet')
        axes[0, 1].set_title('e2 (Normal Strain YY)')
        axes[0, 1].axis('off')
        
        axes[1, 0].imshow(gamma, cmap='jet')
        axes[1, 0].set_title('gamma (Shear Strain)')
        axes[1, 0].axis('off')
        
        axes[1, 1].imshow(sigma, cmap='jet')
        axes[1, 1].set_title('sigma (Von Mises)')
        axes[1, 1].axis('off')
    else:
        plt.figure(figsize=(8, 8))
        if component == 'e1':
            plt.imshow(e1, cmap='jet')
            plt.title('e1 (Normal Strain XX)')
        elif component == 'e2':
            plt.imshow(e2, cmap='jet')
            plt.title('e2 (Normal Strain YY)')
        elif component == 'gamma':
            plt.imshow(gamma, cmap='jet')
            plt.title('gamma (Shear Strain)')
        elif component == 'sigma':
            plt.imshow(sigma, cmap='jet')
            plt.title('sigma (Von Mises)')
        plt.colorbar()
        plt.axis('off')
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    else:
        plt.show()
    plt.close()


def compute_strain_from_displacement(displacement, method='finite_difference'):
    """
    Compute strain from displacement field using finite differences
    Args:
        displacement: [2, H, W] displacement field (u, v)
        method: Method to compute gradients ('finite_difference' or 'sobel')
    Returns:
        strain: [4, H, W] strain field (e1, e2, gamma, sigma)
    """
    if isinstance(displacement, torch.Tensor):
        u = displacement[0]
        v = displacement[1]
    else:
        u = torch.tensor(displacement[0])
        v = torch.tensor(displacement[1])
    
    # Compute gradients
    if method == 'finite_difference':
        # Use central differences
        dudx = (u[:, 2:] - u[:, :-2]) / 2.0
        dudy = (u[2:, :] - u[:-2, :]) / 2.0
        dvdx = (v[:, 2:] - v[:, :-2]) / 2.0
        dvdy = (v[2:, :] - v[:-2, :]) / 2.0
        
        # Pad to original size
        dudx = F.pad(dudx, (1, 1, 0, 0), mode='replicate')
        dudy = F.pad(dudy, (0, 0, 1, 1), mode='replicate')
        dvdx = F.pad(dvdx, (1, 1, 0, 0), mode='replicate')
        dvdy = F.pad(dvdy, (0, 0, 1, 1), mode='replicate')
    else:
        # Use Sobel filters
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], 
                              dtype=u.dtype, device=u.device).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], 
                              dtype=u.dtype, device=u.device).view(1, 1, 3, 3)
        
        u = u.unsqueeze(0).unsqueeze(0)
        v = v.unsqueeze(0).unsqueeze(0)
        
        dudx = F.conv2d(u, sobel_x, padding=1).squeeze()
        dudy = F.conv2d(u, sobel_y, padding=1).squeeze()
        dvdx = F.conv2d(v, sobel_x, padding=1).squeeze()
        dvdy = F.conv2d(v, sobel_y, padding=1).squeeze()
    
    # Compute strain components
    exx = dudx  # Normal strain in x
    eyy = dvdy  # Normal strain in y
    exy = 0.5 * (dudy + dvdx)  # Engineering shear strain
    
    # Principal strains
    e1 = 0.5 * (exx + eyy) + 0.5 * torch.sqrt((exx - eyy)**2 + 4 * exy**2)
    e2 = 0.5 * (exx + eyy) - 0.5 * torch.sqrt((exx - eyy)**2 + 4 * exy**2)
    
    # Shear strain (gamma)
    gamma = 2 * exy
    
    # Von Mises equivalent strain
    sigma = torch.sqrt(0.5 * ((exx - eyy)**2 + exx**2 + eyy**2 + 6 * exy**2))
    
    strain = torch.stack([e1, e2, gamma, sigma], dim=0)
    return strain


def load_model(model_class, checkpoint_path, device='cuda'):
    """
    Load a trained model from checkpoint
    Args:
        model_class: Model class to instantiate
        checkpoint_path: Path to checkpoint file
        device: Device to load model on
    Returns:
        model: Loaded model
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = model_class()
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    return model


def predict_on_image_pair(displacement_model, strain_model, ref_img_path, def_img_path, 
                          device='cuda', visualize=True):
    """
    Predict displacement and strain on a single image pair
    Args:
        displacement_model: Trained Shiftia
        strain_model: Trained Tensia
        ref_img_path: Path to reference image
        def_img_path: Path to deformed image
        device: Device to run inference on
        visualize: Whether to visualize results
    Returns:
        Dictionary with predictions
    """
    from torchvision import transforms
    from PIL import Image
    
    # Load images
    ref_img = Image.open(ref_img_path).convert('RGB')
    def_img = Image.open(def_img_path).convert('RGB')
    
    # Transform
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    
    ref_tensor = transform(ref_img).unsqueeze(0).to(device)
    def_tensor = transform(def_img).unsqueeze(0).to(device)

    H_orig, W_orig = ref_tensor.shape[2], ref_tensor.shape[3]

    # Create image pair
    image_pair = torch.cat([
        ref_tensor.mean(dim=1, keepdim=True),
        def_tensor.mean(dim=1, keepdim=True)
    ], dim=1)

    # Predict
    results = {}

    if displacement_model:
        displacement_model.eval()
        with torch.no_grad():
            _, displacement, _exxsh = displacement_model(image_pair)
        # Rescale from model-output-pixel units to original-image-pixel units
        _, _, H_pred, W_pred = displacement.shape
        displacement[:, 0] *= W_orig / W_pred
        displacement[:, 1] *= H_orig / H_pred
        results['displacement'] = displacement[0].cpu()
    
    if strain_model:
        strain_model.eval()
        with torch.no_grad():
            strain = strain_model(image_pair)
        results['strain'] = strain[0].cpu()
    
    # Visualize
    if visualize:
        if 'displacement' in results:
            visualize_displacement(results['displacement'], 
                                 save_path='displacement_pred.png')
        if 'strain' in results:
            visualize_strain(results['strain'], 
                           save_path='strain_pred.png')
    
    return results
