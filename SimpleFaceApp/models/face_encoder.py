import torch
import cv2
import torchvision.transforms as transforms
import numpy as np
from PIL import Image
from facenet_pytorch import InceptionResnetV1

class FaceEncoder:
    """
    Use InceptionResnetV1 (FaceNet) to extract 512-dimensional face embeddings.
    """
    def __init__(self):
        self.model = None
        
        # Transformations
        self.transform = transforms.Compose([
            transforms.Resize((160, 160)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
        # Device configuration
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def load_model(self):
        """Lazy load the model"""
        if self.model is None:
            print(f"Loading FaceNet model on {self.device}...")
            self.model = InceptionResnetV1(pretrained='vggface2').eval().to(self.device)

    def encode(self, face_img):
        """
        Extract features from a face crop.
        :param face_img: Cropped face image (BGR from OpenCV)
        :return: Numpy array (512,)
        """
        try:
            self.load_model()
            
            # OpenCV (BGR) -> RGB -> PIL
            rgb_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb_img)
            
            # Transform and move to device
            face_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
            
            # Predict
            with torch.no_grad():
                embedding = self.model(face_tensor)
            
            # Move to CPU and normalize
            embedding = embedding.squeeze().cpu().numpy()
            norm = np.linalg.norm(embedding)
            if norm == 0:
                return embedding
            return embedding / norm
            
        except Exception as e:
            print(f"Error encoding face: {e}")
            return None
