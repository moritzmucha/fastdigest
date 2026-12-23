from typing import (
    Any,
    Dict,
    Iterable,
    Iterator,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

class TDigest:
    """
    Class containing the t-digest data structure.

    :param optional max_centroids:
        Number of centroids to maintain. A lower value enables a
        smaller memory footprint and faster computation speed at the
        cost of some accuracy. 0 disables compression. Default is 1000.
    """

    def __init__(self, max_centroids: int = 1000) -> None:
        """
        Creates an empty new TDigest instance.

        :param optional max_centroids:
            Number of centroids to maintain. A lower value enables a
            smaller memory footprint and faster computation speed at the
            cost of some accuracy. 0 disables compression. Default is 1000.
        :raises ValueError: If `max_centroids` is negative or exceeds the platform limit.
        """
        ...

    @staticmethod
    def from_values(
        x: Sequence[float],
        w: Optional[Union[Sequence[float], float]] = None,
        max_centroids: int = 1000,
    ) -> "TDigest":
        """
        Creates a new TDigest from a sequence of numeric values.

        :param x: Sequence of numeric values.
        :param optional w:
            Weights. This can be either a sequence of the same length as `x`,
            or a scalar that will be used as the weight for the entire batch.
            If `None` (default), each value has a weight of 1.
        :param optional max_centroids:
            Number of centroids to maintain. A lower value enables a
            smaller memory footprint and faster computation speed at the
            cost of some accuracy. 0 disables compression. Default is 1000.
        :raises ValueError: For non-finite values, non-positive or non-finite weights, or invalid `max_centroids`.
        """
        ...

    @staticmethod
    def from_bytes(data: bytes) -> "TDigest":
        """
        Deserialize a TDigest from its binary representation.

        :param data: Binary representation produced by `to_bytes()`.
        :return: TDigest instance.
        """
        ...

    @staticmethod
    def from_dict(tdigest_dict: Dict[str, Any]) -> "TDigest":
        """
        Construct a TDigest from a dict representation.

        The dict must have a key "centroids" mapping to a list of centroids.
        Each centroid should be a dict with keys "m" (float) and "c" (float).
        Other summary fields are optional and are inferred from the centroids
        when omitted.

        :param tdigest_dict: Dict with centroids.
        :return: TDigest instance.
        """
        ...

    @property
    def max_centroids(self) -> int:
        """
        Instance parameter controlling the maximum size (number of centroids)
        of the data structure.

        :return: Maximum number of centroids parameter.
        """
        ...

    @max_centroids.setter
    def max_centroids(self, value: int) -> None:
        ""
        ...

    @property
    def n_values(self) -> int:
        """
        Total number of individual data points fed into this TDigest.

        :return: Number of values ingested.
        """
        ...

    @property
    def n_centroids(self) -> int:
        """
        Number of centroids currently in this TDigest.

        Equivalent to `len(digest)`.

        :return: Number of centroids.
        """
        ...

    @property
    def centroids(self) -> List[Tuple[float, float]]:
        """
        List of centroids in the TDigest as tuples of (mean, weight).

        :return: List of (mean, weight) tuples.
        """
        ...

    def mass(self) -> float:
        """
        Returns the total weight of all data points fed into this TDigest.

        :return: Sum of all centroid weights.
        """
        ...

    def sum(self) -> float:
        """
        Returns the weighted sum of all ingested values.

        :return: Weighted sum of all values.
        """
        ...

    def min(self) -> float:
        """
        Returns the minimum of all ingested values.

        :return: Minimum value.
        :raises ValueError: If the digest is empty.
        """
        ...

    def max(self) -> float:
        """
        Returns the maximum of all ingested values.

        :return: Maximum value.
        :raises ValueError: If the digest is empty.
        """
        ...

    def is_empty(self) -> bool:
        """
        Returns True if no data has been ingested yet.

        :return: True if empty, False otherwise.
        """
        ...

    def merge(self, other: "TDigest") -> "TDigest":
        """
        Merges this TDigest with another, returning a new instance.

        Equivalent to the `+` operator.

        If the instances have different `max_centroids` parameters, the result
        will use the higher value.

        :param other: Other TDigest instance.
        :return: New TDigest representing the merged data.
        """
        ...

    def merge_inplace(self, other: "TDigest") -> None:
        """
        Merges another TDigest into `self`, modifying the calling object
        in-place.

        Equivalent to the `+=` operator.

        :param other: Other TDigest instance.
        """
        ...

    def rescale_weights(self, factor: float, *, drop_underflow: bool = False) -> None:
        """Multiply existing weights by a factor in (0, 1] without flushing.

        Absolute mass affects rank interpolation. Raises ValueError for
        invalid factors or an unrepresentable stored weight or aggregate.
        Set drop_underflow to discard merged centroids whose weight rounds
        to zero, provided at least one survives. Pending weights stay strict.
        """
        ...

    def batch_update(
        self,
        x: Sequence[float],
        w: Optional[Union[Sequence[float], float]] = None,
    ) -> None:
        """
        Updates the TDigest in-place with a sequence of numeric values.

        :param x: Sequence of values to add.
        :param optional w:
            Weights. This can be either a sequence of the same length as `x`,
            or a scalar that will be used as the weight for the entire batch.
            If `None` (default), each value has a weight of 1.
        :raises ValueError: For invalid data or weights, or mismatched lengths in a non-empty batch.
        """
        ...

    def update(self, x: float, w: Optional[float] = None) -> None:
        """
        Updates the TDigest in-place with a numeric value.

        Optimized for low-latency single updates (by writing to an internal
        buffer that is merged lazily).

        :param x: Value to add.
        :param optional w: Weight for `x`. Default is `None` (1).
        :raises ValueError: If `x` or `w` is invalid.
        """
        ...

    def quantile(self, q: float) -> float:
        """
        Estimates the value at the given relative rank/cumulative probability
        `q`.

        Inverse function of `cdf(x)`.

        :param q: Float between 0 and 1.
        :return: Estimated quantile value.
        :raises ValueError: If `q` is outside [0, 1] or the digest is empty.
        """
        ...

    def quantile_vec(self, q: Sequence[float]) -> List[float]:
        """
        Estimates the value at the given relative ranks/cumulative probabilities
        `q`.

        Inverse function of `cdf_vec(x)`.

        :param q: Sequence of floats between 0 and 1.
        :return: List of estimated quantile values.
        :raises ValueError: If any value is outside [0, 1] or the digest is empty.
        """
        ...

    def percentile(self, p: float) -> float:
        """
        Estimates the value at a given cumulative probability (percentile).

        Equivalent to `quantile(p/100)`.

        :param p: Number between 0 and 100 (cumulative probability in percent).
        :return: Estimated percentile value.
        :raises ValueError: If `p` is outside [0, 100] or the digest is empty.
        """
        ...

    def median(self) -> float:
        """
        Estimates the median value.

        Equivalent to `quantile(0.5)`.

        :return: Estimated median.
        :raises ValueError: If the digest is empty.
        """
        ...

    def iqr(self) -> float:
        """
        Estimates the interquartile range (IQR).

        Equivalent to `quantile(0.75) - quantile(0.25)`.

        :return: Estimated IQR.
        :raises ValueError: If the digest is empty.
        """
        ...

    def cdf(self, x: float) -> float:
        """
        Estimates the cumulative distribution function (CDF) at the value `x`.

        Inverse function of `quantile(q)`.

        :param x: Value for which to compute the CDF.
        :return: Float between 0 and 1 representing cumulative probability.
        :raises ValueError: If the digest is empty.
        """
        ...

    def cdf_vec(self, x: Sequence[float]) -> List[float]:
        """
        Estimates the cumulative distribution function (CDF) at the values `x`.

        Inverse function of `quantile_vec(q)`.

        :param x: Sequence of values for which to compute the CDF.
        :return: List of CDF(x) floats between 0 and 1.
        :raises ValueError: If the digest is empty.
        """
        ...

    def probability(self, x1: float, x2: float) -> float:
        """
        Estimates the probability of finding a value in the interval
        [`x1`, `x2`].

        Equivalent to `cdf(x2) - cdf(x1)`.

        :param x1: Lower bound of the interval.
        :param x2: Upper bound of the interval.
        :return: Float between 0 and 1 representing probability.
        :raises ValueError: If `x1 > x2` or the digest is empty.
        """
        ...

    def mean(self) -> float:
        """
        Returns the weighted arithmetic mean (`sum() / mass()`).

        :return: Arithmetic mean.
        :raises ValueError: If the digest is empty.
        """
        ...

    def trimmed_mean(self, q1: float, q2: float) -> float:
        """
        Estimates the trimmed mean (truncated mean) of the data,
        excluding values below the `q1` and above the `q2` quantiles.

        :param q1: Lower quantile threshold (`0 <= q1 < q2`).
        :param q2: Upper quantile threshold (`q1 < q2 <= 1`).
        :return: Trimmed mean value.
        :raises ValueError: If the quantile bounds are invalid or the digest is empty.
        """
        ...

    def mad(self) -> float:
        """
        Estimates the median absolute deviation (MAD) of the distribution.

        :return: Estimated MAD.
        :raises ValueError: If the digest is empty.
        """
        ...

    def var(self) -> float:
        """
        Estimates the population variance of the distribution.

        :return: Estimated population variance.
        :raises ValueError: If the digest is empty.
        """
        ...

    def std(self) -> float:
        """
        Estimates the standard deviation of the distribution.

        Equivalent to `var() ** 0.5`.

        :return: Estimated standard deviation.
        :raises ValueError: If the digest is empty.
        """
        ...

    def skew(self) -> float:
        """
        Estimates the population skewness of the distribution.
        Returns `NaN` if centroid variance is zero.

        :return: Estimated skewness.
        :raises ValueError: If the digest is empty.
        """
        ...

    def kurtosis(self, excess: bool = True) -> float:
        """
        Estimates the population kurtosis of the distribution.
        Returns `NaN` if centroid variance is zero.

        :param excess: If True (default), return Fisher excess kurtosis;
            if False, return Pearson kurtosis.
        :return: Estimated kurtosis.
        :raises ValueError: If the digest is empty.
        """
        ...

    def is_normal(self, alpha: float = 0.05) -> bool:
        """
        Performs a Kolmogorov-Smirnov test to determine if the ingested data
        follows a normal distribution.

        The test returns True when it does not reject normality at level
        `alpha`.

        :param optional alpha:
            Significance level (`0 < alpha < 1`). Default is 0.05.
        :return: True if normal, False otherwise.
        :raises ValueError: If `alpha` is outside (0, 1) or the digest is empty.
        """
        ...

    def to_bytes(self) -> bytes:
        """
        Returns a serialized binary representation of the TDigest.

        :return: Binary representation of the TDigest.
        """
        ...

    def to_dict(self) -> Dict[str, Union[float, int, List[Dict[str, float]]]]:
        """
        Returns a dict representation of the TDigest.

        The returned dict contains a "centroids" list, where each centroid
        is represented as a dict with keys "m" and "c".
        It also contains instance parameters such as `max_centroids`.
        The centroid means and weights are approximate summaries of the data.

        :return: Dict representation of the TDigest.
        """
        ...

    def equals(self, other: "TDigest") -> bool:
        """
        Checks equality between two TDigest instances.

        Returns True if all centroids, properties, and `max_centroids` are
        exactly identical, otherwise False.

        Raises TypeError if `other` is not a TDigest.

        :param other: Other TDigest instance.
        :return: True if equal, False otherwise.
        """
        ...

    def copy(self) -> "TDigest":
        """
        Returns a copy of the TDigest instance.

        Changes to either digest do not affect the other.

        :return: Copy of the TDigest instance.
        """
        ...

    def __copy__(self) -> "TDigest":
        """
        Returns a copy of the TDigest instance.

        Changes to either digest do not affect the other.

        :return: Copy of the TDigest instance.
        """
        ...

    def __deepcopy__(self) -> "TDigest":
        """
        Returns a copy of the TDigest instance.

        Changes to either digest do not affect the other.

        :return: Copy of the TDigest instance.
        """
        ...

    def __reduce__(self) -> Tuple[object, Tuple[Any, ...]]:
        """
        Enables pickle support by returning a tuple (callable, args) that
        can be used to reconstruct the TDigest.

        :return: Tuple of (reconstruction function, arguments).
        """
        ...

    def __bool__(self) -> bool:
        """
        Returns True if the TDigest is not empty.

        :return: True if not empty, False otherwise.
        """
        ...

    def __len__(self) -> int:
        """
        Returns the number of centroids in the TDigest.

        :return: Number of centroids.
        """
        ...

    def __iter__(self) -> Iterator[Tuple[float, float]]:
        """
        Returns an iterator over the list of centroids.

        :return: Iterator over centroid (mean, weight) tuples.
        """
        ...

    def __repr__(self) -> str:
        """
        Returns a string representation of the TDigest.

        :return: String representation of the TDigest.
        """
        ...

    def __eq__(self, other: Any) -> bool:
        """
        Check equality between TDigest and another object.

        Equivalent to `self.equals(other)`, but comparisons with different
        types will return False instead of raising an error.

        :param other: Any Python object.
        :return: True if equal, False otherwise.
        """
        ...

    def __ne__(self, other: Any) -> bool:
        """
        Check inequality between TDigest and another object.

        Equivalent to `not self.equals(other)`, but comparisons with different
        types will return True instead of raising an error.

        :param other: Any Python object.
        :return: False if equal, True otherwise.
        """
        ...

    def __add__(self, other: "TDigest") -> "TDigest":
        """
        Merge this TDigest with another, returning a new TDigest.

        Equivalent to `self.merge(other)`, but using the `+` operator.

        :param other: Other TDigest instance.
        :return: New TDigest representing the merged data.
        """
        ...

    def __iadd__(self, other: "TDigest") -> "TDigest":
        """
        Merge another TDigest into this one in-place.

        Equivalent to `self.merge_inplace(other)`, but using the `+=` operator.

        :param other: Other TDigest instance.
        :return: The modified TDigest instance.
        """
        ...

def merge_all(
    digests: Iterable[TDigest], max_centroids: Optional[int] = None
) -> TDigest:
    """
    Merge an iterable of TDigests into a single new instance.

    If `max_centroids` is provided, the new instance will use this value.
    Otherwise, will inherit the largest `max_centroids` parameter found in the
    input TDigests.

    :param digests: Iterable of TDigest instances to merge.
    :param optional max_centroids:
        Parameter to be used for the new instance.
        If `None` (default), the value is determined from the input TDigests.
    :return: New TDigest representing the merged data.
    """
    ...

__version__: str
