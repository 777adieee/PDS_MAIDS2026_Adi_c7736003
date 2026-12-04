import numpy as np

scores = np.array([
    [55, 62, 71, 68],
    [78, 85, 88, 90],
    [45, 50, 48, 52],
    [90, 92, 94, 96],
    [60, 65, 70, 75]
])

# Task 1
print(scores.shape)
print(scores.shape[0])
print(scores.shape[1])

# Task 2
student_avg = scores.mean(axis=1)
assessment_avg = scores.mean(axis=0)
print(student_avg)
print(assessment_avg)

# Task 3
passed_all = np.all(scores >= 40, axis=1)
print(passed_all)
print(passed_all.sum())

# Task 4
distinction = student_avg >= 70
print(distinction)
print(student_avg[distinction])

# Task 5
normalised = (scores - scores.min()) / (scores.max() - scores.min())
print(normalised)

# Task 6
above_mean = scores[scores > scores.mean()]
print(above_mean)
print(len(above_mean))
