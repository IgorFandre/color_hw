import numpy as np 


def GrayWorld(image: np.ndarray):
    """
    GrayWorld algorithm for automatic white balance.
    Args:
        image: Image (height, width, 3)
    Returns:
        white_point: Estimated white point multipliers normalized
            by the green channel, shape (3,)
    """
    white_point = np.mean(image, axis=(0, 1))
    return white_point / white_point[1]


def MaxRGB(image: np.ndarray):
    """
    MaxRGB algorithm for automatic white balance.
    Args:
        image: Image (height, width, 3)
    Returns:
        white_point: Estimated white point multipliers normalized
            by the green channel, shape (3,)
    """
    white_point = np.max(image, axis=(0, 1))
    return white_point / white_point[1]


def GrayEdge(image: np.ndarray):
    """
    Gray-Edge style AWB: average RGB on high-gradient pixels (luminance), then
    normalize by the green channel

    Args:
        image: Image (height, width, 3)

    Returns:
        white_point: Shape (3,), illuminant estimate normalized by green.
    """
    grad_y, grad_x = np.gradient(np.mean(image, axis=-1))
    grad_avg = np.sqrt(grad_x ** 2 + grad_y ** 2)
    grad_mask = grad_avg > np.mean(grad_avg)
    if np.any(grad_mask):
        white_point = np.mean(image[grad_mask], axis=0)
    else:
        white_point = np.mean(image, axis=(0, 1))
    return white_point / white_point[1]
