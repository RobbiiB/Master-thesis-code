import numpy as np
from functools import partial
from matplotlib import pyplot as plt
from space_time_config import Spacetime_config as stc

class Equipotential_surface():
    def __init__(self, metric_name:str, g_max_frac:float = 0, a:float=0.01, M:float = 1, L:str="const"):
        self.spacetime_config = stc(metric_name=metric_name, g_max_frac=g_max_frac,a = a, M = M, L=L)
        
    def update_params(self,**kwargs):
        self.spacetime_config.update_params(kwargs=kwargs)
        
    ##Shift W such that min of W=0
    def W(self,r,theta):
        W=self.W_raw(r,theta)
        W = W-np.min(W)
        return W

    def W_raw(self,r,theta):
        D = self.Delta(r)
        sin = np.sin(theta)
        # psi = self.psi(r,theta)
        M = self.mass_func(r)
        S = self.Sigma(r,theta)
        l = self.L(r,theta)
        a = self.spacetime_config.a
        W = np.log(np.abs(sin))     \
            + 0.5*np.log(np.abs(D)) \
            - 0.5*np.log(np.abs(2*M*r*(l-a*sin**2)**2/S - l**2 + a**2*sin**2 + r**2*sin**2)) 
        return W
    
    
    def find_rms(self,r_min:float=3,r_max:float=10, target_ply:int=4)->float:
        theta=np.pi/2
        L_type = self.spacetime_config.L_type
        self.update_params(L_type="const_ms")
        r=np.linspace(r_min,r_max,num=1000)
        # self.update_params(rms=r_min)
        # W = self.W_raw(r=r,theta=theta)
        # if np.min(np.gradient(W))<0:
        #     raise ValueError("r_min too large")
        # self.update_params(rms=r_max)
        # W = self.W_raw(r=r,theta=theta)
        # if np.min(np.gradient(W))>0:
        #     raise ValueError("r_max too small")
        
        
        def binary_rms_search(r_range,target_ply:int=4,ply:int=0)->float:
            rms = (r_range[0]+r_range[1])/2
            # print(rms)
            
            
            # print(rms)
            if ply==target_ply:
                return rms
            self.update_params(rms=rms)
            W = self.W_raw(r=r,theta=theta) 
            # plt.figure()
            # plt.plot(r,W)
            # plt.axvline(rms)
            # plt.show()    
            if np.gradient(W)[np.argwhere(r>rms)[0]-1]>0:
                new_range = (rms,r_range[1])
                rms = binary_rms_search(new_range,target_ply,ply+1)
            elif np.gradient(W)[np.argwhere(r>rms)[0]-1]<0:
                new_range = (r_range[0],rms)
                rms = binary_rms_search(new_range,target_ply,ply+1)
            else:
                return rms
            return rms

        rms = binary_rms_search((r_min,r_max),target_ply=target_ply)

        self.update_params(L_type=L_type)
        return rms
    
    def find_rmb(self,r_min:float=3,r_max:float=10, target_ply:int=4)->float:
        theta=np.pi/2
        r=np.linspace(r_min,r_max,num=1000)
        L_type = self.spacetime_config.L_type
        self.update_params(L_type="const_mb")

        def binary_rmb_search(r_range,target_ply:int=4,ply:int=0)->float:
            rmb = (r_range[0]+r_range[1])/2
            if ply==target_ply:
                return rmb
            self.update_params(rmb=rmb)
            W = self.W_raw(r=rmb,theta=theta)
            if W > 0:
                new_range = (rmb,r_range[1])
                rmb = binary_rmb_search(new_range,target_ply,ply+1)
            elif W < 0:
                new_range = (r_range[0],rmb)
                rmb = binary_rmb_search(new_range,target_ply,ply+1)
            return rmb
        rmb = binary_rmb_search((r_min,r_max),target_ply=target_ply)
        self.update_params(L_type=L_type)
        return rmb
    




    def ut_up(self,r,theta):
        M = self.mass_func(r)
        S = self.Sigma(r,theta)
        l = self.L(r,theta)
        a = self.spacetime_config.a
        sin2 = np.sin(theta)**2
        g_tp = -2*M*r*a*sin2/S
        g_pp = sin2*(r**2 + a**2 + 2*M*r*a**2*sin2/S)
        return np.exp(self.W_raw(r,theta))*(g_pp + l*g_tp)/(self.Delta(r)*sin2)

    def dr_W(self,r,theta):
        M = self.mass_func(r)
        M_ = self.drm_func(r)
        a = self.spacetime_config.a
        l = self.L(r,theta)
        S = self.Sigma(r,theta)
        D = self.Delta(r)
        sin = np.sin(theta)
        cos = np.cos(theta)
        psi = self.psi(r,theta)

        dr_W = ((r-M-M_*r)*sin*psi - D*sin**2*(l-a*sin)**2 * (M*a**2*cos**2 - M*r**2 +M_*r*S)/S**2 - r*sin**2)
        return dr_W
        
    def dth_W(self,r,theta):
        M = self.mass_func(r)
        M_ = self.drm_func(r)
        a = self.spacetime_config.a
        l = self.L(r,theta)
        S = self.Sigma(r,theta)
        D = self.Delta(r)
        sin = np.sin(theta)
        cos = np.cos(theta)
        psi = self.psi(r,theta)

        dth_W = sin*cos*(D*psi-D*sin**2*2*a*M*r*(l**2*a +2*a*sin**2*(r**2+a**2) - 2*l*(r**2+a**2))/S**2-r**2-a**2)
        return dth_W

    def dr_th(self,r,theta): #equation 2.12
        M = self.mass_func(r)
        M_ = self.drm_func(r)
        a = self.spacetime_config.a
        l = self.L(r,theta)
        S = self.Sigma(r,theta)
        D = self.Delta(r)
        sin = np.sin(theta)
        cos = np.cos(theta)
        psi = self.psi(r,theta)

        num = sin*(2*r-2*M-2*M_*r-D*self.dr_ln_psi(r,theta))
        den = D*(2*cos-sin*self.dth_ln_psi(r,theta))

        return -num/den

    def psi(self,r,theta):
        M = self.mass_func(r)
        a = self.spacetime_config.a
        l = self.L(r,theta)
        S = self.Sigma(r,theta)
        D = self.Delta(r)
        sin = np.sin(theta)
        #return (2*M*r*(l-a*sin**2)**2 / S - l**2 + sin**2*(r**2+a**2))
        return l**2 * (2*M*r/S - 1) - l*4*M*r*a*sin**2/S + sin**2 * (r**2 + a**2 +2*M*r*a**2*sin**2/S)

    def dr_ln_psi(self,r,theta):
        M = self.mass_func(r)
        M_ = self.drm_func(r)
        S = self.Sigma(r,theta)
        a = self.spacetime_config.a
        l = self.L(r,theta)
        sin = np.sin(theta)
        psi = self.psi(r,theta)

        return (2*r*sin**2 +2*((M+M_*r)/S - 2*M*r**2/S**2)*(l-a*sin**2)**2)/psi
    
    def dth_ln_psi(self,r,theta):
        M = self.mass_func(r)
        M_ = self.drm_func(r)
        S = self.Sigma(r,theta)
        a = self.spacetime_config.a
        l = self.L(r,theta)
        sin = np.sin(theta)
        cos = np.cos(theta)
        psi = self.psi(r,theta)

        return (8*M*r*(a**2*sin**3*cos - a*sin*cos*l)/S + 4*M*r*sin*cos*a**2*(l-a*sin**2)**2/S**2 + 2*sin*cos*(r**2+a**2))/psi
        
    def L(self,r,theta)->float:
        return self.spacetime_config.L(r,theta)
    
    def L_kepler(self,r)->float:
        return self.spacetime_config.L_kepler(r)

    def L_rms(self)->float:
        return self.spacetime_config.L_rms()
        
    def mass_func(self, r:float )->float:
        return self.spacetime_config.mass_func(r)
        
    def drm_func(self,r)->float:
        return self.spacetime_config.drm_func(r)
    
    def Delta(self,r)->float:
        return self.spacetime_config.Delta(r)
    
    def Sigma(self,r,theta)->float:
        return self.spacetime_config.Sigma(r,theta)
    
    def f(self,r,theta)->float:
        return self.spacetime_config.f(r,theta)
    
    def solve_loop(self,N,r_0,dr, th_0 = np.pi/2,r_min:float=3.0): #solving for the equipotential surface 
        th = np.array([th_0])
        r = np.array([r_0])
        dth = 0

        for _ in range(N):
            r = np.append(r,r[-1]+dr)
            dth =  dr*self.dr_th(r[-1],th[-1])

            # print(dth)
            th = np.append(th,th[-1]+dth)
            
            # print(r)
            # print(r)
            # print(th)
            if r[-1]<r_min*self.spacetime_config.M:
                break
            if np.cos(th[-1])>0:
                r=r[:-1]
                th=th[:-1]
                break
            if np.sin(th[-1])<0:
                break


        return (r, th)

def rth_to_xz(r,th)->tuple:
    x =r*np.sin(th)
    z=-r*np.cos(th)
    return (x,z)


if __name__=="__main__":
    eps1 = Equipotential_surface("Kerr",g_max_frac = 1, a=-0.5, L="const_mb") 
    # eps2 = Equipotential_surface("Kerr",g_max_frac = 0.5, a=0.6, L="const") 
    # eps3 = Equipotential_surface("Kerr",g_max_frac = 0.5, a=0.7, L="const") 
    # eps4 = Equipotential_surface("Zha",g_max_frac = 0.5, a=0.5, L="const") 
    rmb = eps1.find_rmb(3,15,14)
    print(rmb)

    eps1.update_params(rmb=rmb)

    r= np.linspace(4,10,1000)
    W1 = eps1.W_raw(r,theta=np.pi/2)
    dW = np.gradient(W1)
    ddW = np.gradient(dW)

    # print(dW)
    print(r[np.argmin(dW)])
    print(W1[-1])
    # W2 = eps2.W(r,theta=np.pi/2)
    # W3 = eps3.W(r,theta=np.pi/2)
    # W4 = eps4.W(r,theta=np.pi/2)
    print(ddW[np.argmin(dW)-3:np.argmin(dW)+3])
    plt.figure()
    plt.plot(r, W1, c = "r", label=f"a = {eps1.spacetime_config.metric_name}")
    # plt.plot(r,dW)
    # plt.plot(r,ddW)
    plt.axvline(r[np.argmin(dW)])
    # plt.axvline()
    plt.axhline()
    # eps1.spacetime_config.r_ms()
    # plt.plot(r, W2, c = "g", label=f"a = {eps2.spacetime_config.metric_name}")
    # plt.plot(r, W3, c = "b", label=f"a = {eps3.spacetime_config.metric_name}")
    # plt.plot(r, W4, c = "y", label=f"a = {eps4.spacetime_config.metric_name}")

    # N = 2000000 ## maximum number of steps (this will probably not be reached)
    # dr = -0.0001 ## the step siz in the r direction
    # th_0 = np.pi/2+0.0001 ## the initial value of theta, not that it is not exactly 0.5*pi as that would be problematic 
    # ## inital values for different runs of r 
    # r_0 = 25 
    # r,th = eps1.solve_loop(N,r_0,dr,th_0)
    # x,z = rth_to_xz(r,th)
    # plt.plot(x,z, c= "r", label=f"{eps1.metric_name}")
    # r,th = eps2.solve_loop(N,r_0,dr,th_0)
    # x,z = rth_to_xz(r,th)
    # plt.plot(x,z, c= "b", label=f"{eps2.metric_name}")
    # r,th = eps3.solve_loop(N,r_0,dr,th_0)
    # x,z = rth_to_xz(r,th)
    # plt.plot(x,z, c= "g", label=f"{eps3.metric_name}")
    # r,th = eps4.solve_loop(N,r_0,dr,th_0)
    # x,z = rth_to_xz(r,th)
    # plt.plot(x,z, c= "y", label=f"{eps4.metric_name}")
    # plt.legend()
    # plt.ylim(-0.1,0.1)
    plt.show()
