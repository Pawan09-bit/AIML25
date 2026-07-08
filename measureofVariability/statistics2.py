# Mean Absolute Deviation(MAD)
import pandas as pd
import matplotlib.pyplot as plt
import  numpy as np
import  seaborn as sns
sec_a = np.array([75 ,65,73,68,72,67])
sec_b = np.array([90,47,43,96,93,51])

sec_a_mean= np.mean(sec_a)
sec_b_mean= np.mean(sec_b)
no = np.array([1,2,3,4,5,6])
# print(sec_a_mean,sec_b_mean)
# plt.scatter(sec_a,no, color="red",label="Section A")
# plt.scatter(sec_b,no, color="blue",label="Section B")
# plt.plot(np.full_like(no,sec_a_mean),no,color="green")
# plt.legend()
# plt.show()

#MAD-Mean Absolute Deviation
sec_a_mad = np.sum(abs(sec_a-sec_a_mean)) / len(sec_a)
sec_b_mad = np.sum(abs(sec_b-sec_b_mean)) / len(sec_b)
print(sec_a_mad,sec_b_mad) # jo 0 ke near hota hai wo kam spread hota hai aur usko ham select karte hai

#standard Deviation
sec_a_std =np.std(sec_a)
sec_b_std =np.std(sec_b)
print(sec_a_std,sec_b_std)


#variance Deviation
sec_a_var =np.var(sec_a)
sec_b_var =np.var(sec_b)
print(sec_a_var,sec_b_var)


