import copy
import unittest

from scripts.train_terminal_pose_quality import validate_pose_continuation


class PoseContinuationTests(unittest.TestCase):
    def configs(self):
        old=dict(epochs=20,manifest_sha256='fixed',labels='fixed',lr=1e-4,k=4,
            output_dir='old',checkpoint_dir='old',
            source_sha256={'scripts/train_terminal_pose_quality.py':'old',
                           'model.py':'same','labels.py':'same'})
        new=copy.deepcopy(old)
        new.update(output_dir='new',checkpoint_dir='new')
        return old,new

    def test_default_budget_is_locked(self):
        old,new=self.configs()
        validate_pose_continuation(old,new)
        new['epochs']=40
        with self.assertRaises(ValueError):validate_pose_continuation(old,new)

    def test_extension_only_increases_budget(self):
        old,new=self.configs();new['epochs']=40
        validate_pose_continuation(old,new,allow_epoch_extension=True)
        for budget in (20,10):
            new['epochs']=budget
            with self.assertRaises(ValueError):
                validate_pose_continuation(old,new,allow_epoch_extension=True)

    def test_scientific_changes_stay_locked(self):
        old,new=self.configs();new['epochs']=40
        for key,value in [('labels','changed'),('manifest_sha256','changed'),('lr',2e-4),('k',8)]:
            bad=copy.deepcopy(new);bad[key]=value
            with self.assertRaises(ValueError):
                validate_pose_continuation(old,bad,allow_epoch_extension=True)

    def test_runtime_permission_does_not_allow_model_or_label_change(self):
        old,new=self.configs();new['epochs']=40
        new['source_sha256']['scripts/train_terminal_pose_quality.py']='new'
        with self.assertRaises(ValueError):
            validate_pose_continuation(old,new,allow_epoch_extension=True)
        validate_pose_continuation(old,new,allow_epoch_extension=True,allow_trainer_runtime_change=True)
        for key in ('model.py','labels.py'):
            bad=copy.deepcopy(new);bad['source_sha256'][key]='changed'
            with self.assertRaises(ValueError):
                validate_pose_continuation(old,bad,allow_epoch_extension=True,allow_trainer_runtime_change=True)


if __name__=='__main__':unittest.main()
