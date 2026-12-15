"""Loss-function excerpt from the two-origin paired-response pilot."""

FIELDS = ('lig_translation_velocity', 'lig_rotation_velocity', 'lig_torsion_velocity', 'prot_frame_translation_velocity', 'prot_frame_rotation_velocity', 'prot_chi_velocity')


def loss(torch,data,pred,coefficient):
    absolute=[];response=[];preserve=[];head=[]
    u,v=pred
    for j,name in enumerate(FIELDS):
        m=data['changed'][j];other=data['steady'][j]
        a,b=data['a'][j],data['b'][j]
        if m.any():
            scale=data['scales'][j]
            du,dv=(u[j][m]-a[m])/scale,(v[j][m]-b[m])/scale
            truth=(a[m]-b[m]).flatten()
            estimate=(u[j][m]-v[j][m]).flatten()
            absolute.append(.5*(du.square().mean()+dv.square().mean()))
            response.append((du-dv).square().mean())
            head.append(dict(head=name,projection=float(estimate.detach().dot(truth)/truth.square().sum()),
                 cosine=float(torch.nn.functional.cosine_similarity(estimate.detach(),truth,dim=0)),
                 relative=float((estimate.detach()-truth).norm()/truth.norm()),
                 source_error=float(du.detach().square().mean().sqrt()),safe_error=float(dv.detach().square().mean().sqrt())))
        if other.any():
            scale=[1.,1.,1.,.5,.25,.5][j]
            err=torch.cat([(u[j]-a)[other].flatten(),(v[j]-b)[other].flatten()])/scale
            preserve.append(err.square().mean())
    terms=[torch.stack(values).mean() for values in (absolute,response,preserve)]
    result=terms[0]+coefficient*terms[1]+terms[2]
    return result,dict(i=data['i'],q=data['q'],terms=[float(t.detach()) for t in terms],heads=head)
