"""Exact square-world C4/D4 coordinate normalization; no navigation actions supplied."""
import torch
from torch import nn


class GoalCoordinateFrame(nn.Module):
    """Rotate vector fields toward the goal; optionally reflect for single robots.

    Coordinates remain normalized. Own position rotates about the world center;
    displacements and velocities rotate about zero. Scalar slots stay untouched.
    World action logits are gathered from canonical-frame logits using the inverse
    direction mapping. Buffers are derived from checkpoint metadata, not weights.
    """
    def __init__(self, specification, dimension):
        super().__init__()
        if set(specification) != {'type','max_obstacles','slot_size','max_destinations','team'}:
            raise ValueError('invalid coordinate-frame specification')
        if specification['type'] not in ('goal-octant-d4-v1','goal-quadrant-c4-v1'):
            raise ValueError('unsupported coordinate frame')
        self.reflect = specification['type'] == 'goal-octant-d4-v1'
        m,s,k,team=(specification[n] for n in ('max_obstacles','slot_size','max_destinations','team'))
        if type(m) is not int or m<0 or type(k) is not int or k<0 or s not in (4,6) or type(team) is not bool:
            raise ValueError('invalid coordinate-frame layout')
        expected=4+m*s+(2+3*k if k else 0)+(8 if team else 0)
        if expected != dimension:
            raise ValueError('coordinate-frame dimension mismatch')
        pairs=[(0,1),(2,3)]
        for i in range(m):
            pairs.append((4+i*s,5+i*s))
            if s==6:pairs.append((8+i*s,9+i*s))
        if k:
            for i in range(k):pairs.append((4+m*s+2+3*i,4+m*s+3+3*i))
        if team:
            pairs.extend(((dimension-8,dimension-7),(dimension-5,dimension-4),(dimension-3,dimension-2)))
        self.register_buffer('indices',torch.tensor([j for pair in pairs for j in pair]),persistent=False)
        offset=torch.zeros(1,len(pairs),2);offset[:,0]=.5
        self.register_buffer('offset',offset,persistent=False)
        self.register_buffer('actions',torch.arange(9),persistent=False)

    def forward(self, observations):
        shape=observations.shape
        flat=observations.reshape(-1,shape[-1])
        goal=flat[:,2:4]
        horizontal=goal[:,0].abs()>=goal[:,1].abs()
        turns=torch.where(horizontal,torch.where(goal[:,0]>=0,0,2),torch.where(goal[:,1]>=0,1,3))
        vectors=flat.index_select(1,self.indices).reshape(flat.shape[0],-1,2)-self.offset
        x,y=vectors.unbind(-1)
        odd=(turns%2==1)[:,None]
        rx=torch.where(odd,y,x)*torch.where(turns<2,1.,-1.)[:,None]
        ry=torch.where(odd,x,y)*torch.where((turns==0)|(turns==3),1.,-1.)[:,None]
        reflected=ry[:,1]<0 if self.reflect else torch.zeros_like(turns,dtype=torch.bool)
        ry=ry*torch.where(reflected,-1.,1.)[:,None]
        rotated=torch.stack((rx,ry),-1)+self.offset
        output=flat.clone()
        output.index_copy_(1,self.indices,rotated.flatten(1))
        heading=(self.actions[None]-1-2*turns[:,None])%8
        heading=torch.where(reflected[:,None],-heading,heading)%8
        permutation=torch.where(self.actions[None]==0,0,heading+1)
        return output.reshape(shape),permutation.reshape(*shape[:-1],9)
