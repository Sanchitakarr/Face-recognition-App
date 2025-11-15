import pickle

file_path = './known_faces.pkl'

# Open the file in binary mode for reading ('rb')
with open(file_path, 'rb') as file:
    data = pickle.load(file)

# Now 'data' contains the deserialized Python object.
# You can print it or work with it as a normal Python variable.
print(data)
