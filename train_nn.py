# train_nn.py

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# ----------------------------
# 1. เตรียมข้อมูลตัวอย่าง
# ----------------------------
# ขนาดบ้าน (ตร.ม.) -> ราคา (x1000)
X = np.array([[30], [50], [70], [90], [110]], dtype=np.float32)
y = np.array([[100], [150], [200], [250], [300]], dtype=np.float32)

# แปลงเป็น Tensor
X_tensor = torch.from_numpy(X)
y_tensor = torch.from_numpy(y)

# ----------------------------
# 2. สร้างโมเดล Neural Network
# ----------------------------
class SimpleNN(nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(1, 16)   # ชั้นซ่อน มี 16 neuron
        self.fc2 = nn.Linear(16, 1)   # Output 1 ค่า

    def forward(self, x):
        x = torch.relu(self.fc1(x))  # ใช้ ReLU activation
        x = self.fc2(x)
        return x

model = SimpleNN()

# ----------------------------
# 3. Loss function และ Optimizer
# ----------------------------
criterion = nn.MSELoss()            # Mean Squared Error
optimizer = optim.Adam(model.parameters(), lr=0.01)

# ----------------------------
# 4. เทรนโมเดล
# ----------------------------
epochs = 500
for epoch in range(epochs):
    # Forward
    y_pred = model(X_tensor)
    loss = criterion(y_pred, y_tensor)

    # Backward
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch+1) % 50 == 0:
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")

# ----------------------------
# 5. ทดสอบทำนาย
# ----------------------------
test = torch.tensor([[60]], dtype=torch.float32)
predicted = model(test).item()
print(f"\nบ้านขนาด 60 ตร.ม. ราคาประมาณ: {predicted:.2f}")
