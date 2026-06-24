import h5py
import matplotlib.pyplot as plt

f = h5py.File("data/STEAD/chunk1.hdf5","r")

data_group = f["data"]

first_trace = list(data_group.keys())[0]

waveform = data_group[first_trace][:]

print("Trace Name:", first_trace)
print("Shape:", waveform.shape)

plt.figure(figsize=(12,5))

plt.plot(waveform[:,0])

plt.title(first_trace)
plt.xlabel("Sample")
plt.ylabel("Amplitude")

plt.show()

f.close()