"""Upload a validated layout bank once; sample and mask resets entirely on device."""
import torch


class TensorLayoutBank:
    def __init__(self, config, num_envs, device):
        layouts=config.episode_layouts
        self.count=len(layouts);self.training_count=self.count-self.count//4
        self.evaluation=False;self.num_envs=num_envs;self.device=device
        self.ids=torch.full((num_envs,),-1,dtype=torch.int64,device=device)
        self.candidates=torch.empty_like(self.ids)
        self.initial_candidates=torch.empty_like(self.ids)
        r=2 if config.team else 1;m=config.observations.max_obstacles;k=config.observations.max_destinations
        self.starts=torch.empty(self.count,r,2,device=device)
        self.targets=torch.empty_like(self.starts)
        self.routes=torch.zeros(self.count,r,k,2,device=device)
        self.obstacles=torch.zeros(self.count,m,3,device=device)
        self.velocities=torch.zeros(self.count,m,2,device=device)
        self.lower=torch.zeros_like(self.velocities);self.upper=torch.zeros_like(self.velocities)
        for i,layout in enumerate(layouts):
            starts=layout.team.starts if layout.team else layout.map.start_pool
            routes=layout.team.routes if layout.team else (layout.route,) if layout.route else ()
            targets=tuple(route.destinations[0] for route in routes) if routes else layout.map.target_pool
            self.starts[i]=torch.tensor([(p.x,p.y) for p in starts],device=device)
            self.targets[i]=torch.tensor([(p.x,p.y) for p in targets],device=device)
            for robot,route in enumerate(routes):
                self.routes[i,robot,:len(route.destinations)]=torch.tensor([(p.x,p.y) for p in route.destinations],device=device)
            for j,o in enumerate(layout.map.obstacles):
                self.obstacles[i,j]=torch.tensor((o.center.x,o.center.y,o.radius),device=device)
                self.lower[i,j]=torch.tensor((o.center.x,o.center.y),device=device)
                self.upper[i,j]=self.lower[i,j]
            for j,o in enumerate(layout.map.dynamic_obstacles,start=len(layout.map.obstacles)):
                self.obstacles[i,j]=torch.tensor((o.center.x,o.center.y,o.radius),device=device)
                self.velocities[i,j]=torch.tensor((o.velocity.x,o.velocity.y),device=device)
                self.lower[i,j]=torch.tensor((o.lower.x,o.lower.y),device=device)
                self.upper[i,j]=torch.tensor((o.upper.x,o.upper.y),device=device)

    def select(self, mask, rng, ids=None):
        if ids is None:
            low=self.training_count if self.evaluation else 0
            high=self.count if self.evaluation else self.training_count
            # Choose a different layout on every real reset, without rejection loops.
            torch.randint(high-low-1,(self.num_envs,),generator=rng,out=self.candidates)
            previous=self.ids-low
            sampled=self.candidates+(self.candidates>=previous).to(torch.int64)
            torch.randint(high-low,(self.num_envs,),generator=rng,out=self.initial_candidates)
            ids=torch.where((previous >= 0) & (previous < high-low), sampled, self.initial_candidates)+low
        self.ids.copy_(torch.where(mask,ids,self.ids))

    def masked(self, current, values, mask):
        shape=(self.num_envs,)+(1,)*(current.ndim-1)
        current.copy_(torch.where(mask.reshape(shape),values.index_select(0,self.ids),current))
