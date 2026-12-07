import tensorflow as tf

from qewton.backends.linalg import LinAlgBackend


class TensorflowLinAlgBackend(LinAlgBackend[tf.Tensor]):

    @staticmethod
    def svd(x: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        S, U, V = tf.linalg.svd(x)
        return U, S, V

    @staticmethod
    def pca(x: tf.Tensor, q=None) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        S, U, V = tf.linalg.svd(x)
        return U[:, :q], S[:q], V[:, :q]

    @staticmethod
    def norm(x: tf.Tensor, order=None, axis=None, keepdims=False) -> tf.Tensor:
        # NumPy's default: the 2-norm of vectors, the Frobenius norm of matrices
        order = "euclidean" if order is None else order
        return tf.norm(x, ord=order, axis=tuple(axis) if isinstance(axis, list) else axis, keepdims=keepdims)

    @staticmethod
    def det(x: tf.Tensor) -> tf.Tensor:
        return tf.linalg.det(x)

    @staticmethod
    def inv(x: tf.Tensor) -> tf.Tensor:
        return tf.linalg.inv(x)

