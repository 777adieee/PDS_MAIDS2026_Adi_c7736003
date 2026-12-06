import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

print(matplotlib.__version__)

# Line & Markers
plt.plot(np.array([0, 6]), np.array([0, 250]))
plt.show()

plt.plot(np.array([3, 8, 1, 10, 5, 7]))
plt.show()

plt.plot(np.array([3, 8, 1, 10]), marker="o")
plt.show()

# Title & Labels
x = np.array([80, 85, 90, 95, 100, 105, 110, 115, 120, 125])
y = np.array([240, 250, 260, 270, 280, 290, 300, 310, 320, 330])
plt.plot(x, y)
plt.title("Sports Watch Data")
plt.xlabel("Average Pulse")
plt.ylabel("Calorie Burnage")
plt.show()

# Subplots
x = np.array([0, 1, 2, 3])
y = np.array([3, 8, 1, 10])
plt.subplot(2, 1, 1)
plt.plot(x, y)
plt.subplot(2, 1, 2)
plt.plot(x, np.array([10, 20, 30, 40]))
plt.show()

# Scatter & Colormap
x1 = np.array([5, 7, 8, 7, 2, 17, 2, 9, 4, 11, 12, 9, 6])
y1 = np.array([99, 86, 87, 88, 111, 86, 103, 87, 94, 78, 77, 85, 86])
plt.scatter(x1, y1, color="hotpink")

x2 = np.array([2, 2, 8, 1, 15, 8, 12, 9, 7, 3, 11, 4, 7, 14, 12])
y2 = np.array([100, 105, 84, 105, 90, 99, 90, 95, 94, 100, 79, 112, 91, 80, 85])
plt.scatter(x2, y2, color="#88c999")
plt.show()

colors = np.array([0, 10, 20, 30, 40, 45, 50, 55, 60, 70, 80, 90, 100])
plt.scatter(x1, y1, c=colors, cmap="viridis")
plt.colorbar()
plt.show()

# Bar, Histogram, Pie
plt.bar(["A", "B", "C", "D"], [3, 8, 1, 10], color="red")
plt.show()

plt.hist(np.random.normal(170, 10, 250))
plt.show()

plt.pie([35, 25, 25, 15], labels=["Apples", "Bananas", "Cherries", "Dates"])
plt.legend(title="Four Fruits:")
plt.show()

# Seaborn
sns.kdeplot(np.random.normal(size=1000))
plt.show()

iris = sns.load_dataset("iris")
sns.lineplot(x="sepal_length", y="sepal_width", data=iris)
plt.show()

g = sns.FacetGrid(iris, col="species")
g.map(plt.plot, "sepal_width")
plt.show()

flights = sns.load_dataset("flights")
g = sns.PairGrid(flights)
g.map(plt.plot)
plt.show()

sns.barplot(x="species", y="sepal_length", data=iris)
plt.show()

sns.boxplot(x="species", y="sepal_width", data=iris)
plt.show()

sns.pairplot(data=iris, hue="species")
plt.show()

tips = sns.load_dataset("tips")
sns.heatmap(tips.corr(numeric_only=True))
plt.show()
