from abc import ABCMeta, abstractmethod
import torch


class Matching(metaclass=ABCMeta):
    """An abstract class for a method that perform matching from the input pairs"""

    def __init__(self):
        super().__init__()
        self.device = torch.device(
            "cuda:{}".format(0) if torch.cuda.is_available() else "cpu"
        )
        torch.set_grad_enabled(False)


    @abstractmethod
    def match_pairs(self, im1_path, im2_path, **kwargs):
        """
        The model detects correspondences from a pair of images.
        All steps that are required to estimate the correspondences by a method
        are implemented here.
        Input:
            im1_path, im2_path: the paths of the input image pair.
            other args depend on the model.

        Return:
            matches: the detected matches stored as numpy array with shape Nx4,
                     N is the number of matches.
            kpts1, kpts2: the keypoints used for matching. For methods that don't
                    explicitly define keypoints, e.g., SparseNCNet,
                    the keypoints are the locations of points that get matched.
            scores: the matching score or confidence of each correspondence.
                    Notices, matching scores are defined differently across methods.
                    For NN matcher, they can be the cosine distance of descriptors;
                    For SuperGlue, they are the probablities in the OT matrix; ..etc.
        """
