// Read Darwin's physical process footprint, including Metal allocations.
// Restrict traversal to the process we started and its immediate descendants.
#include <libproc.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <stdint.h>
static uint64_t tree(int pid,int depth){
    if(depth>8)return 0;
    struct rusage_info_v4 info;
    if(proc_pid_rusage(pid,RUSAGE_INFO_V4,(rusage_info_t *)&info))return 0;
    uint64_t memory=info.ri_phys_footprint;
    pid_t children[512];
    int n=proc_listpids(PROC_PPID_ONLY,pid,children,sizeof children);
    for(int i=0;i<n/(int)sizeof(pid_t);++i) memory+=tree(children[i],depth+1);
    return memory;
}
uint64_t current_usage(int pid){return pid>1 ? tree(pid,0) : 0;}
int pressure(void){
    int value=-1;
    size_t size=sizeof(value);
    if(sysctlbyname("kern.memorystatus_vm_pressure_level",&value,&size,0,0))return -1;
    return value;
}
