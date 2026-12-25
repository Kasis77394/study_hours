import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


rng = np.random.default_rng(2)
hours = rng.uniform(1, 10, 100)
sleep = rng.uniform(4, 9, 100)
score = 6*hours + 3*sleep + 10 + rng.normal(0, 4, 100)
df=pd.DataFrame({"hours":hours, "sleep":sleep, "score": score})
x_hours=(df["hours"]-df["hours"].mean())/df["hours"].std()
x_sleep=(df["sleep"]-df["sleep"].mean())/df["sleep"].std()
X=np.column_stack([np.ones(len(df)),x_hours,x_sleep])
print(X.shape)
print(np.linalg.matrix_rank(X))
y=df["score"].values
w=np.linalg.inv(X.T@X)@X.T@y
y_pred=X@w
slop_hours=w[1]/df["hours"].std()
slop_sleep=w[2]/df["sleep"].std()
intercept=w[0]-slop_hours*df["hours"].mean()-slop_sleep*df["sleep"].mean()
print(slop_sleep,slop_hours,intercept)
new_score=intercept+slop_hours*5+slop_sleep*7
print(new_score)

plt.scatter(y, y_pred, label="students")
plt.plot([y.min(), y.max()], [y.min(), y.max()], color="red", label="perfect prediction")
plt.xlabel("Actual score")
plt.ylabel("Predicted score")
plt.legend()
plt.show()