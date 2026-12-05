import pandas as pd

# File Access Modes
# r  : Read only (default)
# r+ : Read and write
# w  : Write only (overwrites)
# w+ : Write and read (overwrites)
# a  : Append only
# a+ : Append and read

# Opening a File
# File_object = open(r"File_Name", "Access_Mode")

# Closing a File
# File_object.close()

# Writing to a File
# File_object.write(str1)
# File_object.writelines(L)

# Reading from a File
# File_object.read([n])
# File_object.readline([n])
# File_object.readlines()

# Opening & Closing
file1 = open("MyFile1.txt", "a")
file1.close()

with open("MyFile1.txt", "r") as f:
    data = f.read()
    print(data)

# Read and Write
file1 = open("myfile.txt", "w")
L = ["This is Delhi \n", "This is Paris \n", "This is London \n"]
file1.write("Hello \n")
file1.writelines(L)
file1.close()

file1 = open("myfile.txt", "r+")
print(file1.read())

file1.seek(0)
print(file1.readline())

file1.seek(0)
print(file1.read(9))

file1.seek(0)
print(file1.readline(9))

file1.seek(0)
print(file1.readlines())
file1.close()

# Append vs Write
file1 = open("myfile.txt", "w")
file1.writelines(L)
file1.close()

file1 = open("myfile.txt", "a")
file1.write("Today \n")
file1.close()

file1 = open("myfile.txt", "r")
print(file1.readlines())
file1.close()

file1 = open("myfile.txt", "w")
file1.write("Tomorrow \n")
file1.close()

file1 = open("myfile.txt", "r")
print(file1.readlines())
file1.close()

# Pandas CSV
df = pd.DataFrame({"Name": ["Tom", "James", "Ricky"], "Age": [25, 26, 25]})
df.to_csv("data.csv", index=False)
print(pd.read_csv("data.csv"))
