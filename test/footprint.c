// Darwin physical footprint (not virtual address reservations or JS heap).
// Only inspect the supplied disposable Chrome tree, or the named WebKit
// children and test application of a specific CoreSimulator launchd.
#include <libproc.h>
#include <sys/resource.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <signal.h>
static int ios;
static volatile sig_atomic_t stopped;
static void finish(int sig){stopped=1;}
static uint64_t millis(void){
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return 1000*(uint64_t)t.tv_sec + t.tv_nsec/1000000;
}
static void sample(int pid,int depth){
    char label[256]={0};
    struct rusage_info_v4 info;
    if(depth>6 || !proc_name(pid,label,sizeof label))return;
    if(!ios){
        char exe[PROC_PIDPATHINFO_MAXSIZE];
        if(proc_pidpath(pid,exe,sizeof exe)>0){
            const char *name=strrchr(exe,'/');
            if(name)strlcpy(label,name+1,sizeof label);
        }
    }
    if(ios && depth>0 && strcmp(label,"PicoLab") && strncmp(label,"com.apple.WebKit.",17))return;
    if(!(ios && depth==0) && proc_pid_rusage(pid,RUSAGE_INFO_V4,(rusage_info_t *)&info)==0){
        const char *role=strstr(label,"Renderer")||strstr(label,"WebContent")?"content":
             strstr(label,"GPU")?"gpu":strstr(label,"Networking")?"network":
             !depth || !strcmp(label,"PicoLab")?"app":"other";
        printf(",%d:%s:%llu:%llu:%llu",pid,role,info.ri_phys_footprint,
               info.ri_resident_size,info.ri_lifetime_max_phys_footprint);
    }
    if(ios && depth>=1)return;
    pid_t kids[1024];
    int n=proc_listpids(PROC_PPID_ONLY,pid,kids,sizeof kids);
    for(int i=0;i<n/(int)sizeof(pid_t);i++)sample(kids[i],depth+1);
}
int main(int argc,char **argv){
    if(argc!=4)return 2;
    ios=!strcmp(argv[1],"sim");
    int root=atoi(argv[2]),seconds=atoi(argv[3]);
    if((!ios && strcmp(argv[1],"chrome")) || root<=1 || seconds<=0 || seconds>300)return 2;
    signal(SIGTERM,finish);signal(SIGINT,finish);
    uint64_t start=millis();
    while(!stopped && millis()-start<1000*seconds && !kill(root,0)){
        printf("%llu",millis()-start);
        sample(root,0);
        putchar('\n');fflush(stdout);
        usleep(50000);
    }
    return 0;
}
