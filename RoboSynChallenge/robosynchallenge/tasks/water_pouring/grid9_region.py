"""Uniform sampling inside a measured polygon's equal-area grid cells."""
import numpy as np


def sample_region(region, cell, rng):
    from robosynchallenge.managers.events import _point_in_polygon
    if 'cells' not in region:
        row,col=divmod(cell,3);x,y=region['x'],region['y']
        return np.array([rng.uniform(x[0]+(x[1]-x[0])*row/3,x[0]+(x[1]-x[0])*(row+1)/3),rng.uniform(y[0]+(y[1]-y[0])*col/3,y[0]+(y[1]-y[0])*(col+1)/3)])
    x0,x1,y0,y1=region['cells'][cell]['box']
    for _ in range(10000):
        x,y=rng.uniform(x0,x1),rng.uniform(y0,y1)
        if any(_point_in_polygon(x,y,p['outer']) and not any(_point_in_polygon(x,y,h) for h in p.get('holes',[])) for p in region['polygons']):
            return np.array([x,y])
    raise RuntimeError(f'Water region cell {cell} has no sampleable area')
