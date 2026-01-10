#LINEAR REGRESSION



It deals with Continuos data.
*   Dependent Variable : predicted value or target
*   Independent  Variable : which is already given in the program



import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error


 PREPARE THE DATA

X = np.array([[1],[2],[3],[4],[5]])

y = np.array([20,40,50,65,80])

model = LinearRegression()
model.fit(X,y)

y_pred = model.predict(X)

mae = mean_absolute_error(y,y_pred)
print("Mean Absolute Error (MAE):",mae)

mse = mean_squared_error(y,y_pred)
print("Mean Squared Error (MSE):",mse)

rmse = np.sqrt(mse)
print("Root Mean Squared Error (RMSE):",rmse)

VISUALIZE THE DATA

plt.scatter(X, y, color='blue', label='Actual Data')
plt.plot(X, y_pred, color='red', linewidth=2, label='Linear Regression Fit')
plt.xlabel('X')
plt.ylabel('y')
plt.title('Linear Regression')
plt.show()
