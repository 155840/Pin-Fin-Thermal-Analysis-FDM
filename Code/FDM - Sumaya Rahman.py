import numpy as np
import matplotlib.pyplot as plt

#Given Parameters
L = 0.2 #length of fin in m
T0 = 475 #Temperature at the fin base in K
TL = 290 # Temperature at the fin tip in K
Ts = 290 #Temperature of the surrounding environment in K
hc = 40 #Convective heat transfer coefficient in W/m2K
P = 0.015 #Perimeter bounding the cross section of the fin in m
k = 240 #Thermal conductivity of fin material in W/mK
Ac = 1.55e-05 #Cross-sectional area of the fin in m2

#Derived constant
α = (hc*P)/(k*Ac) #Alpha is a coefficient (1/m2)
print(f"Alpha is {α}")
m = np.sqrt(α) #Will be used to calculate exponential terms
print(m)

#Analytical solution
a = np.array([[1,1], [np.exp(m*L), np.exp(-m*L)]]) #Creates a 2x2 matrix a
print(a)
b = np.array([T0 - Ts, TL - Ts]) #  Creates vector b 
print(b)
C1, C2 = np.linalg.solve(a, b) #Solves for C1 and C2, which are constants
print(f"C1 = {C1}")
print(f"C2 = {C2}")

#Analytical function
#Calculates exact analytical temperature at x (any position)
def temp_analytical(x): 
    return Ts+C1*np.exp(m*x)+C2*np.exp(-m*x)

#Finite Difference Method
N = 50 #Number of equal segments
h = L/N #Step size
n = N+1 #n is the number of nodes as number of nodes = number of segments + 1
print(n)

A = np.zeros((n, n)) #Coefficient matrix
B = np.zeros(n) #vector
#Initialized to zero, will be filled with coefficients from FDM equations


#Boundary conditions
#First node T0 = 475K
A[0, 0] = 1  
B[0] = T0 
#Last node TL = 290K
A[-1, -1] = 1  
B[-1] = TL

d = 2+α*h**2  #Coefficient of unknown values
rhs = α*Ts*h**2 #right-hand side term
print(f"Interior diagonal = {d}")
print(f"Interior RHS = {rhs}")


for i in range(1, N):
    A[i, i-1] = -1  
    A[i, i] = d #Main diagonal
    A[i, i+1] = -1
    B[i] = rhs #RHS constant

T_fdm = np.linalg.solve(A, B) 
#Solving by performing a linear algebra operation
print(T_fdm)

x = np.linspace(0, L, n) #x coordinates
print(x)

T_an = temp_analytical(x) 
#evaluates analytical temperature at the same position as the FDM solution
print(T_an)


#Absolute Error
error = np.abs(T_fdm - T_an) #Absolute error at each point
max_error = error.max() #Maximum absolute error
print(f"Maximum absolute error = {max_error}")


#Plotting FDM vs Analytical
plt.figure(figsize = (8, 4.5)) 
plt.plot(x, T_fdm, 'r', label = 'FDM Solution')
plt.plot(x, T_an, 'b--', label = 'Analytical Solution')
plt.title('Pin Fin Temperature Distribution: FDM vs Analytical')
plt.xlabel('x (m)')
plt.ylabel('Temperature (K)')
plt.legend(loc = 'upper right')
plt.show()

#Plotting Absolute error
plt.figure(figsize = (8, 4.5))
plt.plot(x, error, 'm')
plt.xlabel('x (m)')
plt.ylabel('Absolute error (K)')
plt.title('Absolute error')
plt.show()
