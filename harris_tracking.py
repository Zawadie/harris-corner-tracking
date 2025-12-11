

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import sobel, gaussian_filter


def create_frame(shift_x=0, shift_y=0):
    img = np.zeros((50, 50), dtype=np.float32)
    img[10+shift_y:25+shift_y, 15+shift_x:35+shift_x] = 1.0
    return img

frame1 = create_frame(0, 0)
frame2 = create_frame(3, 2)        
def harris_corners(image, k=0.04, threshold=0.01):
    Ix = sobel(image, axis=1)
    Iy = sobel(image, axis=0)
    
    Ixx = gaussian_filter(Ix**2, sigma=1)
    Iyy = gaussian_filter(Iy**2, sigma=1)
    Ixy = gaussian_filter(Ix*Iy, sigma=1)
    
    det = Ixx*Iyy - Ixy**2
    trace = Ixx + Iyy
    R = det - k * trace**2
    
    
    corners = np.zeros_like(R)
    corners[R > threshold * R.max()] = 1
    return np.argwhere(corners), R

corner_coords, R = harris_corners(frame1)


best_idx = np.argmax(R[R > 0])
y0, x0 = np.unravel_index(best_idx, R.shape)

print(f"Strongest Harris corner found at: ({x0}, {y0})")


def lucas_kanade(frame1, frame2, px, py, window_size=7):
    half = window_size // 2
    y1, y2 = max(py-half,0), min(py+half+1, frame1.shape[0])
    x1, x2 = max(px-half,0), min(px+half+1, frame1.shape[1])
    
    Ix = sobel(frame1, axis=1)[y1:y2, x1:x2]
    Iy = sobel(frame1, axis=0)[y1:y2, x1:x2]
    It = frame2[y1:y2, x1:x2] - frame1[y1:y2, x1:x2]
    
    A = np.stack((Ix.ravel(), Iy.ravel()), axis=1)
    b = -It.ravel()
    
    if np.linalg.matrix_rank(A) < 2:
        return 0, 0
    flow = np.linalg.lstsq(A, b, rcond=None)[0]
    return flow[0], flow[1]  # u, v

u, v = lucas_kanade(frame1, frame2, x0, y0)
print(f"Optical flow vector: ({u:.2f}, {v:.2f})")


new_x = x0 + u
new_y = y0 + v
print(f"Tracked point in frame 2: ({new_x:.2f}, {new_y:.2f})")


plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.title("Frame 1 + Harris Corners (red)")
plt.imshow(frame1, cmap='gray')
plt.scatter(corner_coords[:,1], corner_coords[:,0], c='red', s=50)
plt.scatter(x0, y0, c='yellow', s=100, label='Tracked corner')
plt.legend()

plt.subplot(1,2,2)
plt.title("Frame 2 + Tracked Point (yellow)")
plt.imshow(frame2, cmap='gray')
plt.scatter(new_x, new_y, c='yellow', s=100)
plt.arrow(x0, y0, u*5, v*5, color='lime', width=0.5, length_includes_head=True,
          label=f'Flow ×5 = ({u*5:.1f}, {v*5:.1f})')
plt.legend()

plt.tight_layout()
plt.show()
