"""Focused checks for semantic projection coordinates and ear association."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import unittest
from types import SimpleNamespace
import numpy as np
import torch
from backend.app.pipeline.face_parse import FaceParser
from backend.app.pipeline.ear_fit import ear_sampling_layout
from backend.app.pipeline.camera import Camera, init_rotation


class FaceRegionTests(unittest.TestCase):
    def test_parser_restores_crop_to_original_coordinates(self):
        class Model:
            def __call__(self, tensor):
                assert tensor.shape == (1,3,512,512)
                np.testing.assert_allclose(tensor[0,:,0,0].numpy(), [-.485/.229,-.456/.224,-.406/.225], rtol=1e-6)
                scores=torch.zeros(1,19,512,512);scores[:,7]=1
                return (scores,)
        parser=FaceParser.__new__(FaceParser);parser.model=Model()
        labels=parser.categories(np.zeros((100,200,3),np.uint8),np.array([[70,30],[110,70]]))
        self.assertEqual(labels.shape,(100,200))
        self.assertEqual(int(labels[50,90]),7)
        self.assertEqual(int(labels[0,0]),0)
        self.assertEqual(int(labels[99,199]),0)

    def test_ears_associate_by_image_location_not_label_side(self):
        vertices=np.array([[-.07,-.02,0],[-.04,.02,0],[.04,-.02,0],[.07,.02,0]])
        masks={'face':np.arange(4),'left_ear':np.array([0,1]),'right_ear':np.array([2,3])}
        cam=Camera(init_rotation(0),np.array([0,0,1.]),100,100,100)
        class Parser:
            def categories(self, image, projected):
                result=np.zeros((100,100),np.uint8)
                result[47:54,41:47]=8
                result[47:54,53:59]=7
                return result
        view=SimpleNamespace(name='front',yaw=0,image=np.zeros((100,100,3),np.uint8))
        layout=ear_sampling_layout(vertices,masks,[view],{'front':cam},Parser())['front']
        self.assertEqual(set(layout)-{'_source_mask'},{'left','right'})
        self.assertLess(layout['left']['source_origin'][0],layout['right']['source_origin'][0])
        self.assertTrue(all(np.all(x['scale']>0) for side,x in layout.items() if not side.startswith('_')))
        self.assertEqual(ear_sampling_layout(vertices,masks,[view],{'front':cam},None),{})
        class OnlyOneEar(Parser):
            def categories(self,image,projected):
                labels=super().categories(image,projected)
                labels[labels==8]=0
                return labels
        one=ear_sampling_layout(vertices,masks,[view],{'front':cam},OnlyOneEar())
        self.assertEqual(set(one['front'])-{'_source_mask'},{'right'})

    def test_geometry_fits_observed_bounds_and_preserves_nose(self):
        from backend.app.pipeline.ear_fit import refine_from_masks
        ear=np.array([[.05,-.02,-.01],[.08,-.02,-.01],[.05,.02,.01],[.08,.02,.01]])
        vertices=np.vstack([ear,[0.,0.,.04]])
        masks={'left_ear':np.arange(4),'right_ear':np.array([],int),'nose':np.array([4])}
        target=(ear-ear.mean(0))*1.08+ear.mean(0)+np.array([.005,.002,.008])
        views=[];cams={};layouts={}
        for angle in (-30,0,30):
            name=str(angle);cam=Camera(init_rotation(angle),np.array([0,0,.6]),1000,1000,1000)
            views.append(SimpleNamespace(name=name,yaw=angle));cams[name]=cam
            uv=cam.project(ear)[0];goal=cam.project(target)[0]
            layouts[name]={'left':{'origin':uv.min(0),'source_origin':goal.min(0),
                                 'scale':(goal.max(0)-goal.min(0))/(uv.max(0)-uv.min(0))}}
        actual,report=refine_from_masks(vertices,masks,views,cams,layouts,np.array([[0,1,2],[1,3,2]]))
        self.assertTrue(report['left']['accepted'])
        np.testing.assert_array_equal(actual[4],vertices[4])
        held=Camera(init_rotation(15),np.array([0,0,.6]),1000,1000,1000)
        before=np.linalg.norm(held.project(ear)[0]-held.project(target)[0])
        after=np.linalg.norm(held.project(actual[:4])[0]-held.project(target)[0])
        self.assertLess(after,before*.3)


if __name__=='__main__':unittest.main()
