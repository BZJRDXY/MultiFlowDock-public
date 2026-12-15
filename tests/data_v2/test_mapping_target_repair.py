"""CPU-only numerical and transactional guards; no production writes."""
import numpy as np
from multiflowdock.data_v2.mapping_target_repair import transport_frame

def test_shared_frame_transport_roundtrip_and_pair_distances():
    rng=np.random.default_rng(5)
    x=rng.normal(size=(30,3))*3
    q,_=np.linalg.qr(rng.normal(size=(3,3)))
    if np.linalg.det(q)<0:q[:,0]*=-1
    t=np.array([10.,-7,5])
    old=x@q.T+t
    new=transport_frame(old,q,t,np.eye(3),np.array([1,2,3]))
    assert np.allclose(new,x+[1,2,3],atol=1e-12)
    back=transport_frame(new,np.eye(3),[1,2,3],q,t)
    assert np.allclose(back,old,atol=1e-12)
    assert np.allclose(np.linalg.norm(old[:,None]-old[None,:],axis=-1),
                       np.linalg.norm(new[:,None]-new[None,:],axis=-1),atol=1e-12)

