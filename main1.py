import numpy as np
import matplotlib.pyplot as plt

study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])
quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88], dtype=float)

def stats(x, name):
    print(f"\n--- {name} ---")
    print(f"Mean: {np.mean(x):.4f}, Median: {np.median(x):.4f}")
    print(f"Pop Variance: {np.var(x, ddof=0):.4f}, Sample Variance: {np.var(x, ddof=1):.4f}")
    print(f"Pop Std: {np.std(x, ddof=0):.4f}, Sample Std: {np.std(x, ddof=1):.4f}")

stats(study_hours, "Study Hours")
stats(quiz_marks, "Quiz Marks")

print(f"\nDot Product: {np.dot(study_hours, quiz_marks)}")
print(f"Covariance (sample): {np.cov(study_hours, quiz_marks, ddof=1)[0,1]:.4f}")
# Safe correlation
if np.std(study_hours)==0 or np.std(quiz_marks)==0:
    print("Correlation: Undefined - zero std deviation")
else:
    print(f"Correlation: {np.corrcoef(study_hours, quiz_marks)[0,1]:.4f}")
    print("Note: Correlation does NOT mean causation. More study is associated with higher marks, not proved as cause.")

# Outlier test
outlier = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 25.0])
stats(outlier, "Outlier (5.0 -> 25.0)")

# Constant vector test
const = np.array([5.,5,5,5,5,5,5,5])
stats(const, "Constant Vector")

# Gradient Descent on standardized data
xs = (study_hours - study_hours.mean())/study_hours.std()
ys = (quiz_marks - quiz_marks.mean())/quiz_marks.std()

def gradient_descent(x, y, lr, iters=200):
    w, b = 0.0, 0.0
    n = len(x)
    losses = []
    for i in range(iters):
        pred = w*x + b
        err = pred - y
        losses.append(float(np.mean(err**2)))
        w -= lr * (2/n) * np.sum(err*x)
        b -= lr * (2/n) * np.sum(err)
    return w, b, losses

for lr in [0.01, 0.1]:
    w, b, losses = gradient_descent(xs, ys, lr)
    print(f"lr={lr}: Final w={w:.4f}, b={b:.4f}, Loss {losses[0]:.4f} -> {losses[-1]:.4f}")

# Plot
_,_,l1 = gradient_descent(xs, ys, 0.01)
_,_,l2 = gradient_descent(xs, ys, 0.1)
plt.figure(figsize=(8,4.5))
plt.plot(l1, label='lr=0.01')
plt.plot(l2, label='lr=0.1')
plt.xlabel('Iteration'); plt.ylabel('MSE Loss (standardized)')
plt.title('Loss vs Iteration - Gradient Descent')
plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
plt.savefig('loss_plot.png', dpi=150)
plt.show()