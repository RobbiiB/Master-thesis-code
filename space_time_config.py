import json
import bisect as bs
import numpy as np
from functools import partial
from matplotlib import pyplot as plt

class Spacetime_config():
    def __init__(self, metric_name:str, g_max_frac:float = 1, a:float=0.01, M:float = 1, L:str="const", omg:str = "const",rms:float=9,rmb:float=6):
        self.metric_name: str = metric_name 
        self.M:float = M #mass of the black hole
        self.a:float = a*self.M #rotation parameter#
        self.L_type:str = L #type of angular momentum distribution#
        self.g_max_frac = g_max_frac
        if self.metric_name in ["Hay","Bar", "EB", "GCSV"]:
            with open("param_vals.txt", "r") as file:
                param_values = json.load(file)
            file.close
                
            index_g_max_val = bs.bisect_left(param_values["a_vals"],self.a)
            self.g_max = param_values["g"][self.metric_name][index_g_max_val]
        # self.g_max = g_max #the maximum value of g

        self.g=0
        self.Omg_type:str = omg
        #metric length parameter probably going to be of the order of the planck length#

        self.rms = rms*M
        self.rmb = rmb*M
        
        if self.metric_name=="Kerr":
            self.g:float = 0
        elif self.metric_name in ["Hay","Bar", "EB", "GCSV"]:
            self.g:float = g_max_frac * self.g_max * self.M
        elif self.metric_name=="KS" or self.metric_name=="Zha":
            self.g:float = g_max_frac * self.M
        elif self.metric_name=="RN":
            self.g:float = g_max_frac * np.sqrt(self.M**2-self.a**2)
    
        
    def update_params(self,kwargs):
        # print(kwargs)
        for kwarg in kwargs:
            try:
                self.__setattr__(kwarg,kwargs[kwarg])
            except:
                print(f"{kwarg} is not a valid kwarg")
            
            if kwarg == "a" and self.metric_name in ["Hay","Bar", "EB", "GCSV"]:
                # self.a = kwargs["a"]
                with open("param_vals.txt", "r") as file:
                    param_values = json.load(file)
                file.close

                index_g_max_val = bs.bisect_left(param_values["a_vals"],self.a)
                self.g_max = param_values["g"][self.metric_name][index_g_max_val]
            
            elif kwarg=="g_max_frac":
                if self.metric_name=="Kerr":
                    self.g:float = 0
                elif self.metric_name in ["Hay", "Bar", "EB", "GCSV"]:
                    self.g:float = kwargs[kwarg] * self.g_max * self.M
                elif self.metric_name=="KS" or self.metric_name=="Zha":
                    self.g:float = kwargs[kwarg] * self.M
                elif self.metric_name=="RN":
                    self.g:float = kwargs[kwarg] * np.sqrt(self.M**2-self.a**2)
            
            
    
    def Omega(self,r,theta)->float:
        if self.Omg_type =="const":
            return 10.0
        if self.Omg_type =="kepler":
            num = np.sqrt(self.mass_func(r)-r*self.drm_func(r))
            den = r**1.5 + self.a*np.sqrt(self.mass_func(r)-r*self.drm_func(r))
            print("Omega", num/den)
            return num/den
        else:
            print("unknown Omega type")
            return 0.0

    def L(self,r,theta)->float:
        if self.L_type=="const":
            L = (self.L_rms() + self.L_mb())/2
            return L
        elif self.L_type=="const_ms":
            L = self.L_rms()
            return L
        elif self.L_type=="const_mb":
            L = self.L_mb()
            return L
        elif self.L_type=="Kepler":
            return self.L_kepler(r)
        elif self.L_type=="Lei":
        
            if r>self.rms:
                return self.L_kepler(r)
            else:
                return self.L_rms()
        else:
            print("unknown L type")
            return 0.0
    
    def L_kepler(self,r)->float:
        M = self.mass_func(r)
        M_ = self.drm_func(r)
        a = self.a
        L = ((r**2 + a**2)*np.sqrt(M-M_*r) - 2*a*M*r**0.5)/(r**1.5 - 2*M*r**0.5 + a * np.sqrt(M-M_*r))
        # print(L)
        return L

    def L_rms(self)->float:
        rms = self.rms
        return self.L_kepler(rms)
    
    def L_mb(self)->float:
        rmb = self.rmb
        return self.L_kepler(rmb)
        

    def mass_func(self, r:float)->float:
        M = self.M
        g = self.g
        if self.metric_name == "KS":
            m = M + r/2 - 0.5*np.sqrt(r**2 - g**2)
            return m
        elif self.metric_name == "Hay":
            m = M * (r**3/(r**3 + g**3))
            return m
        elif self.metric_name == "Bar":
            m = M * (r**2/(r**2 + g**2))**(3/2)
            return m
        elif self.metric_name == "Zha": 
            m=M - g**2/(2*r)*(1-4*M/r +4*M**2/r**2)
            return m 
        elif self.metric_name == "RN": #kerr newmann
            m = M-g**2/(2*r)
            return m 
        elif self.metric_name == "EB":
            m=M - M*np.tanh(g**2/(2*M*r))
            return m
        elif self.metric_name == "GCSV":
            m = M*np.exp(-g**2/(2*M*r))
            return m
        else: 
            self.__setattr__("metric_name", "Kerr")
            return M
        
    def drm_func(self,r)->float: #derivative of the mass function 
        M = self.M
        g = self.g
        if self.metric_name == "KS":
            drm = 0.5 - 0.5*r/np.sqrt(r**2 - g**2)
            return drm
        elif self.metric_name == "Hay":
            drm = M * (3*r**2*g**3/(r**3 + g**3)**2)
            return drm
        elif self.metric_name == "Bar":
            drm = M * (3*r**2*g**2/(r**2 + g**2)**(5/2))
            return drm
        elif self.metric_name == "Zha":
            drm = -4*M*g**2/r**3 + 6*M**2*g**2/r**4 + g**2/(2*r**2)
            return drm
        elif self.metric_name == "RN":
            drm = g**2/(2*r**2)
            return drm
        elif self.metric_name == "EB":
            drm = g**2/(2*r**2)/(np.cosh(g**2/(2*M*r)))**2
            return drm
        elif self.metric_name == "GCSV":
            drm= g**2/(2*r**2)*np.exp(-g**2/(2*M*r))
            return drm
        else: 
            return 0.0
    



    ### These functions don't work IDK why????

    def drdrm_func(self,r)->float:
        M = self.M
        g = self.g
        if self.metric_name == "KS":
            drdrm = 0.5*g**2 / (r**2-g**2)**(1.5)
            return drdrm
        elif self.metric_name == "Hay":
            drdrm = M * 6 * g**3 * r * (g**3-2*r**3)/(g**3+r**3)**3
            return drdrm
        elif self.metric_name == "Bar":
            drdrm = 3*M*r*(2*g**4-3*g**2*r**2)/(g**2+r**2)**(3.5)
            return drdrm
        elif self.metric_name == "Zha":
            drdrm = -g**2*(24*M**2-12*M*r+r**2)/r**5
            return drdrm
        elif self.metric_name == "RN":
            drdrm = -g**2 / (r**3)
            return drdrm
        elif self.metric_name == "EB":
            drdrm = -(2*M*g**2*r - g**4*np.tanh(g**2/(2*M*r)))/(2*M**2*r**4*np.cosh(g**2/(2*M*r))**2)
            return drdrm
        elif self.metric_name == "GCSV":
            drdrm= M*np.exp(-g**2/(2*M*r))* g**2*(g**2-4*M*r)/(4*M**2*r**4)
            return drdrm
        else:
            return 0.0
    
    def alpha(self,r)->float:
        M = self.mass_func(r)
        alpha = 2*M/r**3 - 1/r**2
        return alpha
    
    def alpha_prime(self,r)->float:
        M = self.mass_func(r)
        dM = self.drm_func(r)
        alpha_prime = 6*M/r**2 - 2*dM/r - 2/r
        return alpha_prime
    
    def alpha_double_prime(self,r)->float:
        M = self.mass_func(r)
        dM = self.drm_func(r)
        ddM = self.drdrm_func(r)
        alpha_double_prime = 12*M/r - 12*dM + 2*ddM*r - 2
        return alpha_double_prime
    
    def beta(self,r)->float:
        a = self.a
        M = self.mass_func(r)
        beta = 1 + a**2/r**2 + 2*M/r
        return beta
    
    def beta_prime(self,r)->float:
        a = self.a
        M = self.mass_func(r)
        dM = self.drm_func(r)
        beta_prime = 2*a**2/r - 2*dM*r + 2*M 
        return beta_prime
    
    def beta_double_prime(self,r)->float:
        a = self.a
        dM = self.drm_func(r)
        ddM = self.drdrm_func(r)
        beta_double_prime = 2*a**2 + 2*ddM*r**3 - 4*dM*r**2
        return beta_double_prime


    def r_ms(self)->float:
        
        r= np.linspace(6.5,10,1000)
        def potential(r, epsilon:float=-1)->float:
            alpha = self.alpha(r)
            alpha_prime = self.alpha_prime(r)
            alpha_double_prime = self.alpha_double_prime(r)
            beta = self.beta(r)
            beta_prime = self.beta_prime(r)
            beta_double_prime = self.beta_double_prime(r)

            a = self.a

            V = ((r*beta_prime - beta_double_prime)/(alpha_double_prime-alpha*r)) * epsilon * (alpha_prime**2*r**2/(4*a)**2 - alpha_prime/(2*r) + alpha) + \
                epsilon * (alpha_prime*beta_prime*r**2 / (8*a**2) - beta_prime/(2*r) + beta) + \
                epsilon * ((alpha*r-alpha_double_prime)/(r*beta_prime - beta_double_prime)) * beta_prime**2 * r**2 /(4*a)**2
            return V
        
        V = potential(r)
        # id_min = np.argmin(V)
        # print(r[id_min])
        
        # plt.plot(r,V)
        # plt.axhline()
        # plt.axvline(r[id_min])
        # plt.axhline(potential(r[id_min]))
        


        return 9.0


    #### These work again :)

    def Delta(self,r)->float:
        return r**2 + self.a**2 - 2*r*self.mass_func(r)
    def Sigma(self,r,theta)->float:
        return r**2 + self.a**2 * np.cos(theta)**2
    def f(self,r,theta)->float:
        return 1-2*r*self.mass_func(r)/self.Sigma(r,theta)
    def g_phiphi(self,r,theta):
        s = np.sin(theta)
        a = self.a
        M = self.mass_func(r)
        S = self.Sigma(r,theta)
        return s**2 * (r**2 + a**2 + (2*M*r*a**2*s**2)/S)
    



