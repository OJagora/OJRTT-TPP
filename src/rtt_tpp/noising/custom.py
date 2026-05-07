from __future__ import annotations

"""Custom birth-death noising process for temporal point-process sequences.

This module implements a discrete, event-level perturbation operator that combines:

1. Binomial event killing (existing events can be removed by setting inter-arrival
    values to zero), and
2. Poisson event birth (new synthetic events are injected by overwriting selected
    sequence slots with samples from an exponential distribution).

The process is designed to work on fixed-length padded tensors using a boolean
``mask`` to identify valid sequence positions.
"""

import torch
from torch.distributions import Binomial, Exponential, Poisson

from rtt_tpp.noising.base import BaseNoisingProcess


def _sample_birth_coords(
    n_birth: int,
    coord_dim: int,
    box_min: torch.Tensor,
    box_max: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
    disk_radius: float | None = None,
) -> torch.Tensor:
    """Sample birth coordinates, directly using the unit disk when configured.

    If ``disk_radius`` is provided in 2D, points are sampled uniformly in the
    corresponding disk. Otherwise, symmetric 2D bounds centered at the origin
    are interpreted as a disk of matching radius. All other cases fall back to
    uniform sampling in the configured box.
    """
    if coord_dim == 2:
        sampled_radius: float | None = disk_radius
        if sampled_radius is None and torch.allclose(box_min, -box_max, atol=1.0e-6, rtol=0.0):
            sampled_radius = float(torch.max(torch.abs(torch.stack([box_min, box_max]))).item())

        if sampled_radius is not None and sampled_radius > 0.0:
            theta = 2.0 * torch.pi * torch.rand(n_birth, device=device, dtype=dtype)
            radius = sampled_radius * torch.sqrt(torch.rand(n_birth, device=device, dtype=dtype))
            return torch.stack((radius * torch.cos(theta), radius * torch.sin(theta)), dim=-1)

    span = torch.clamp(box_max - box_min, min=1.0e-6)
    return box_min + torch.rand((n_birth, coord_dim), device=device, dtype=dtype) * span


class CustomPointProcessNoising(BaseNoisingProcess):
    """Birth-death noising process over padded inter-arrival time sequences.

    For a sampled time ``t in (eps, 1]`` the process uses linear schedules:

    - ``kill_prob(t) = clamp(kill_probability * t, 0, 1)``
    - ``birth_rate(t) = clamp(birth_rate * t, 0, +inf)``

    In ``perturb`` and ``perturb_with_coords`` the per-sequence procedure is:

    1. Sample how many events to kill via a Binomial distribution.
    2. Zero selected inter-arrival entries.
    3. Sample how many events to (re)birth via a Poisson distribution.
    4. Fill selected slots with exponential samples whose expected value is
       ``birth_time_scale``.

    Notes:
    - Invalid/padded positions are always masked to zero in the final output.
    - The training target returned by this process is an additive residual
      ``target = noisy - clean`` on valid positions.
    - This operator is stochastic and non-differentiable with respect to the
      discrete birth/kill sampling decisions.

    Representation of TPP sequences:
    - All events are represented in a fixed-length sequence of inter-arrival times.
    - We store this sequence in a padded tensor of shape ``[B, L]`` where ``B`` is the batch size and ``L`` is the maximum sequence length.
    - Alive events are represented by positive inter-arrival values.
    - Killed events are represented by zero inter-arrival values.
    - Free/empty slots are represented by zero inter-arrival values but
      can be distinguished from killed events via the input ``mask`` 
      (valid but currently zero = free, valid and nonzero = alive).
    - Invalid/padded positions are masked out and forced to zero in the output.
    - Padding is necessary to maintain a fixed tensor shape for batch processing, but the noising process only operates on valid positions as indicated by the mask.
    - Padding is also used to ensure that the birth operator has a well-defined capacity (number of valid slots) to sample into, which is important for the Poisson birth sampling step.

    Args:
        kill_probability: Base kill intensity. Effective kill probability grows
            linearly with ``t`` and is clipped to ``[0, 1]``.
            The kill intensity represents the expected fraction of events that will be removed at time ``t=1``. 
            For example, ``kill_probability=0.25`` means that at ``t=1``, approximately 25% of the existing events will be killed on average. 
            The actual kill probability at time ``t`` is scaled linearly as ``kill_probability * t``, so at intermediate times, 
            the expected fraction of events killed will be proportionally less.
        birth_rate: Base birth intensity. Effective Poisson rate grows linearly
            with ``t``. 
            The birth intensity represents the expected number of new events that will be generated at time ``t=1``. 
            For example, ``birth_rate=0.15`` means that at ``t=1``, approximately 0.15 new events will be generated on average. 
            The actual birth rate at time ``t`` is scaled linearly as ``birth_rate * t``, so at intermediate times, the expected number of events generated will be proportionally less.
        birth_time_scale: Mean scale of exponential birth inter-arrival samples.
            Must be positive; values are guarded internally with a small floor.
        birth_coord_min: Optional lower bound for fixed coordinate birth box
            used by ``perturb_with_coords``.
        birth_coord_max: Optional upper bound for fixed coordinate birth box
            used by ``perturb_with_coords``.
        eps: Minimum noise time used by ``sample_time``.
    """
    def __init__(
        self,
        kill_probability: float = 0.25,
        birth_rate: float = 0.15,
        birth_time_scale: float = 1.0,
        birth_coord_min: tuple[float, float] | None = None,
        birth_coord_max: tuple[float, float] | None = None,
        birth_disk_radius: float | None = None,
        eps: float = 1.0e-4,
        t_max: float = 1.0,
        t_sampling_power: float = 1.0,
    ) -> None:
        self.kill_probability = kill_probability
        self.birth_rate = birth_rate
        self.birth_time_scale = birth_time_scale
        self.birth_coord_min = birth_coord_min
        self.birth_coord_max = birth_coord_max
        self.birth_disk_radius = birth_disk_radius
        self.eps = eps
        self.t_max = float(t_max)
        self.t_sampling_power = max(float(t_sampling_power), 1.0e-6)

    def sample_time(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Sample per-item noise times from ``[eps, t_max]``.

        The upper bound is controlled by the optional ``t_max`` constructor
        argument and defaults to ``1.0`` for backward compatibility.
        ``t_sampling_power`` controls concentration: values > 1 bias sampling
        toward lower ``t`` while preserving full support.
        """
        high = max(self.t_max, self.eps)
        u = torch.rand(batch_size, device=device)
        u = u.pow(self.t_sampling_power)
        return u * (high - self.eps) + self.eps

    def _time_to_kill_prob(self, t: torch.Tensor) -> torch.Tensor:
        """Map time ``t`` to a clipped per-item kill probability."""
        return torch.clamp(self.kill_probability * t, min=0.0, max=1.0)

    def _time_to_birth_rate(self, t: torch.Tensor) -> torch.Tensor:
        """Map time ``t`` to a non-negative per-item birth intensity."""
        return torch.clamp(self.birth_rate * t, min=0.0)

    def marginal_prob(self, clean_inter_arrivals: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Approximate ``q(x_t | x_0)`` moments under the birth-death mechanism.

        The returned moments are a practical approximation used for diffusion-style
        training objectives. The mean combines surviving clean mass and expected
        birth mass. The variance combines kill uncertainty and birth noise.

        Args:
            clean_inter_arrivals: Tensor of shape ``[B, L]`` with clean
                inter-arrival values.
            t: Tensor of shape ``[B]`` with per-sequence noise times.

        Returns:
            Tuple ``(mean, std)`` with each tensor shaped ``[B, L]``.
        """
        kill_prob = self._time_to_kill_prob(t).unsqueeze(-1)
        birth_rate = self._time_to_birth_rate(t).unsqueeze(-1)
        birth_mean = torch.full_like(clean_inter_arrivals, self.birth_time_scale)
        birth_var = torch.full_like(clean_inter_arrivals, self.birth_time_scale**2)

        mean = (1.0 - kill_prob) * clean_inter_arrivals + birth_rate * birth_mean
        std = torch.sqrt(
            torch.clamp(
                kill_prob * (1.0 - kill_prob) * clean_inter_arrivals.pow(2) + birth_rate * birth_var,
                min=1.0e-5,
            )
        )
        return mean, std

    def perturb(
        self,
        clean_inter_arrivals: torch.Tensor,
        t: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply stochastic birth-death perturbation on inter-arrival sequences.

        Input/Output contract:
        - ``clean_inter_arrivals``: ``[B, L]``
        - ``t``: ``[B]``
        - ``mask``: ``[B, L]`` (boolean or castable to boolean).
        - returns ``(noisy, target)`` both with shape ``[B, L]``

        Behavior details:
        - Kill operations are sampled only from currently valid positions.
        - Birth operations are placed only into free valid slots, sampled
          without replacement.
        - Invalid positions are forced to zero in both outputs.
        """

        #===========================
        # Step 1: Sample kill/birth parameters from schedules
        #===========================

        batch_size, _ = clean_inter_arrivals.shape
        noisy = clean_inter_arrivals.clone()
        valid_mask = mask.bool()    # The initial mask indicates which positions are valid for perturbation (not padded and can be either alive or free).

        kill_prob = self._time_to_kill_prob(t)      # kill probability per sample for time t, shape [B]
        birth_rate = self._time_to_birth_rate(t)    # birth rate per sample for time t, shape [B]


        #===========================
        # Step 2: Per-sample stochastic birth-death perturbation
        #===========================

        for i in range(batch_size):
            # Identify valid indices for this sample (positions where perturbation can occur)
            # i.e valid positions are those where valid_mask[i] is True (i.e., not padded) 
            # and can be either alive (inter-arrival > 0) or free (inter-arrival = 0)
            valid_idx = torch.nonzero(valid_mask[i], as_tuple=False).squeeze(-1)
            n_valid = int(valid_idx.numel())
            if n_valid == 0:
                continue

            # --------------------------
            # Death step: Sample how many events to kill and zero them out
            # --------------------------
            kill_dist = Binomial(total_count=n_valid, probs=kill_prob[i])   # Sample number of events to kill from a Binomial distribution
            n_kill = min(n_valid, int(kill_dist.sample().item()))           # Ensure we don't kill more events than valid positions


            if n_kill > 0:
                perm = torch.randperm(n_valid, device=clean_inter_arrivals.device)  # Randomly permute valid indices to select which ones to kill
                kill_idx = valid_idx[perm[:n_kill]]                                 # Get the indices of the events to kill
                noisy[i, kill_idx] = 0.0                                            # Set the inter-arrival times of the killed events to zero

            # --------------------------
            # Birth step: Sample how many events to birth and place them in free valid slots
            # --------------------------
            birth_dist = Poisson(rate=birth_rate[i] * n_valid)  # Sample number of events to birth from a Poisson distribution, scaled by the number of valid positions
            n_birth = int(birth_dist.sample().item())           # Get the number of events to birth
            if n_birth > 0:
                alive_idx = (noisy[i] > 0.0) & valid_mask[i]    # Identify currently alive events (nonzero inter-arrival times in valid positions)
                free_idx = torch.nonzero(valid_mask[i] & ~alive_idx, as_tuple=False).squeeze(-1)    # Identify free valid slots (valid positions that are not currently alive)
                n_birth = min(n_birth, int(free_idx.numel()))   # Ensure we don't birth more events than available free slots
                if n_birth == 0:
                    continue

                birth_perm = torch.randperm(int(free_idx.numel()), device=clean_inter_arrivals.device)  # Randomly permute free indices to select which ones to birth into
                birth_idx = free_idx[birth_perm[:n_birth]]  # Get the indices of the slots to birth into
                birth_values = Exponential(
                    torch.full((n_birth,), 1.0 / max(self.birth_time_scale, 1.0e-6), device=noisy.device)
                ).sample()  # Sample inter-arrival times for the new births from an Exponential distribution
                noisy[i, birth_idx] = birth_values.to(noisy.dtype)  # Place the new birth inter-arrival times into the selected free slots

        noisy = noisy * valid_mask.float()  # Ensure that invalid positions are zeroed out in the final output
        target = (noisy - clean_inter_arrivals) * valid_mask.float()    # Compute the target as the difference between the noisy and clean inter-arrival times, masked to valid positions
        return noisy, target

    def _resolve_birth_box(
        self,
        spatial_coords: torch.Tensor,
        valid_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Resolve coordinate bounds used for synthetic birth placement.

        If explicit bounds are configured, they are returned. Otherwise, bounds
        are inferred from the min/max over valid coordinates in the sequence.
        """
        if self.birth_coord_min is not None and self.birth_coord_max is not None:
            box_min = torch.tensor(self.birth_coord_min, device=spatial_coords.device, dtype=spatial_coords.dtype)
            box_max = torch.tensor(self.birth_coord_max, device=spatial_coords.device, dtype=spatial_coords.dtype)
            return box_min, box_max

        valid_coords = spatial_coords[valid_idx]
        return valid_coords.min(dim=0).values, valid_coords.max(dim=0).values

    def perturb_with_coords(
        self,
        clean_inter_arrivals: torch.Tensor,
        spatial_coords: torch.Tensor,
        t: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Perturb inter-arrivals and coordinates with explicit alive/free tracking.

        Compared with ``perturb``, this variant maintains an ``alive_mask`` and
        only spawns births into free valid slots (valid but currently not alive).
        This avoids overwriting already alive events during birth placement.

        Args:
            clean_inter_arrivals: ``[B, L]`` clean inter-arrival values.
            spatial_coords: ``[B, L, D]`` coordinates aligned with sequence slots.
            t: ``[B]`` noise times.
            mask: ``[B, L]`` valid-slot mask.

        Returns:
                        ``(noisy_inter, target, noisy_coords, alive_mask, born_mask)`` where:
            - ``noisy_inter`` has shape ``[B, L]``
            - ``target`` has shape ``[B, L]``
            - ``noisy_coords`` has shape ``[B, L, D]``
            - ``alive_mask`` has shape ``[B, L]``
                        - ``born_mask`` has shape ``[B, L]`` and marks slots that were
                            created by the birth operator during this perturbation call
        """
        batch_size, _ = clean_inter_arrivals.shape
        noisy_inter = clean_inter_arrivals.clone()
        noisy_coords = spatial_coords.clone()
        valid_mask = mask.bool()
        alive_mask = (clean_inter_arrivals > 0.0) & valid_mask
        born_mask = torch.zeros_like(valid_mask)

        kill_prob = self._time_to_kill_prob(t)
        birth_rate = self._time_to_birth_rate(t)

        for i in range(batch_size):
            valid_idx = torch.nonzero(valid_mask[i], as_tuple=False).squeeze(-1)
            if int(valid_idx.numel()) == 0:
                continue

            alive_idx = torch.nonzero(alive_mask[i], as_tuple=False).squeeze(-1)
            n_alive = int(alive_idx.numel())
            if n_alive > 0:
                kill_dist = Binomial(total_count=n_alive, probs=kill_prob[i])
                n_kill = min(n_alive, int(kill_dist.sample().item()))
                if n_kill > 0:
                    kill_perm = torch.randperm(n_alive, device=clean_inter_arrivals.device)
                    kill_idx = alive_idx[kill_perm[:n_kill]]
                    noisy_inter[i, kill_idx] = 0.0
                    alive_mask[i, kill_idx] = False

            capacity = int(valid_idx.numel())
            birth_dist = Poisson(rate=birth_rate[i] * max(capacity, 1))
            n_birth = min(capacity, int(birth_dist.sample().item()))
            if n_birth == 0:
                continue

            free_idx = torch.nonzero(valid_mask[i] & ~alive_mask[i], as_tuple=False).squeeze(-1)
            if int(free_idx.numel()) == 0:
                continue

            n_birth = min(n_birth, int(free_idx.numel()))
            birth_perm = torch.randperm(int(free_idx.numel()), device=clean_inter_arrivals.device)
            birth_idx = free_idx[birth_perm[:n_birth]]

            birth_inter = Exponential(
                torch.full((n_birth,), 1.0 / max(self.birth_time_scale, 1.0e-6), device=noisy_inter.device)
            ).sample()

            box_min, box_max = self._resolve_birth_box(noisy_coords[i], valid_idx)
            birth_coords = _sample_birth_coords(
                n_birth=n_birth,
                coord_dim=noisy_coords.shape[-1],
                box_min=box_min,
                box_max=box_max,
                device=noisy_coords.device,
                dtype=noisy_coords.dtype,
            )

            noisy_inter[i, birth_idx] = birth_inter.to(noisy_inter.dtype)
            noisy_coords[i, birth_idx] = birth_coords.to(noisy_coords.dtype)
            alive_mask[i, birth_idx] = True
            born_mask[i, birth_idx] = True

        noisy_inter = noisy_inter * valid_mask.float()
        target = (noisy_inter - clean_inter_arrivals) * valid_mask.float()
        born_mask = born_mask & valid_mask
        return noisy_inter, target, noisy_coords, alive_mask, born_mask

    def perturb_point_cloud(
        self,
        spatial_coords: torch.Tensor,
        alive_mask: torch.Tensor,
        t: torch.Tensor,
        birth_disk_radius: float | None = None,
        birth_density: float | None = None,
        compact: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply helper-style Glauber thinning + births directly to 2D points.

        This is the spatial analogue of ``sample_glauber`` in the helper files:

        - each alive point survives independently with probability ``e^{-t}``;
        - births are drawn from ``Poisson(π R² ρ (1 - e^{-t}))`` when a disk
          radius ``R`` and density ``ρ`` are available;
        - births are placed uniformly on the disk when a radius is available,
          otherwise they fall back to the configured box.

        Args:
            spatial_coords: ``[B, L, D]`` padded point cloud.
            alive_mask: ``[B, L]`` boolean mask of currently occupied slots.
            t: ``[B]`` noise times.
            birth_disk_radius: Optional explicit radius for disk births.
            birth_density: Optional spatial birth intensity. Defaults to ``1``
                when omitted.
            compact: If ``True``, return a compact single-sample point set with
                all surviving points followed by births. This mode is intended
                for batch size 1 and avoids the padding cap.

        Returns:
            ``(noisy_coords, noisy_alive_mask, born_mask)``.
        """
        batch_size, _, coord_dim = spatial_coords.shape
        if compact and batch_size != 1:
            raise ValueError("compact=True is only supported for batch_size=1")

        noisy_coords = spatial_coords.clone()
        noisy_alive = alive_mask.bool().clone()
        born_mask = torch.zeros_like(noisy_alive)

        radius = self.birth_disk_radius if birth_disk_radius is None else birth_disk_radius
        density = 1.0 if birth_density is None else float(birth_density)

        for i in range(batch_size):
            alive_idx = torch.nonzero(noisy_alive[i], as_tuple=False).squeeze(-1)
            n_alive = int(alive_idx.numel())

            survive_prob = torch.exp(-t[i])
            kill_prob = torch.clamp(1.0 - survive_prob, min=0.0, max=1.0)

            if n_alive > 0:
                kill_dist = Binomial(total_count=n_alive, probs=kill_prob)
                n_kill = min(n_alive, int(kill_dist.sample().item()))
                if n_kill > 0:
                    kill_perm = torch.randperm(n_alive, device=spatial_coords.device)
                    kill_idx = alive_idx[kill_perm[:n_kill]]
                    noisy_alive[i, kill_idx] = False
                    noisy_coords[i, kill_idx] = 0.0

            if compact:
                survivor_idx = torch.nonzero(noisy_alive[i], as_tuple=False).squeeze(-1)
                survivor_coords = noisy_coords[i, survivor_idx]
                valid_idx = torch.nonzero(alive_mask[i], as_tuple=False).squeeze(-1)

                if radius is not None and radius > 0.0:
                    birth_mean = float(torch.pi * (radius**2) * density * kill_prob.item())
                    birth_box_min = torch.tensor([-radius, -radius], device=spatial_coords.device, dtype=spatial_coords.dtype)
                    birth_box_max = torch.tensor([radius, radius], device=spatial_coords.device, dtype=spatial_coords.dtype)
                else:
                    source_coords = survivor_coords if int(survivor_coords.numel()) > 0 else spatial_coords[i, valid_idx]
                    if int(source_coords.numel()) == 0:
                        continue
                    birth_box_min = source_coords.min(dim=0).values
                    birth_box_max = source_coords.max(dim=0).values
                    birth_mean = float(torch.prod(torch.clamp(birth_box_max - birth_box_min, min=1.0e-6)).item() * density * kill_prob.item())

                n_birth = int(Poisson(rate=birth_mean).sample().item())
                if n_birth > 0:
                    birth_coords = _sample_birth_coords(
                        n_birth=n_birth,
                        coord_dim=coord_dim,
                        box_min=birth_box_min,
                        box_max=birth_box_max,
                        device=spatial_coords.device,
                        dtype=spatial_coords.dtype,
                        disk_radius=radius,
                    )
                    noisy_coords_i = torch.cat([survivor_coords, birth_coords], dim=0)
                    noisy_alive_i = torch.ones(noisy_coords_i.shape[0], device=spatial_coords.device, dtype=torch.bool)
                    born_mask_i = torch.zeros_like(noisy_alive_i)
                    born_mask_i[survivor_coords.shape[0]:] = True
                else:
                    noisy_coords_i = survivor_coords
                    noisy_alive_i = torch.ones(noisy_coords_i.shape[0], device=spatial_coords.device, dtype=torch.bool)
                    born_mask_i = torch.zeros_like(noisy_alive_i)

                return noisy_coords_i, noisy_alive_i, born_mask_i

            free_idx = torch.nonzero(~noisy_alive[i], as_tuple=False).squeeze(-1)
            if int(free_idx.numel()) == 0:
                continue

            if radius is not None and radius > 0.0:
                birth_mean = float(torch.pi * (radius**2) * density * kill_prob.item())
                birth_box_min = torch.tensor([-radius, -radius], device=spatial_coords.device, dtype=spatial_coords.dtype)
                birth_box_max = torch.tensor([radius, radius], device=spatial_coords.device, dtype=spatial_coords.dtype)
            else:
                alive_pts = noisy_coords[i, noisy_alive[i]]
                if int(alive_pts.numel()) == 0:
                    alive_pts = spatial_coords[i, alive_idx]
                if int(alive_pts.numel()) == 0:
                    continue
                birth_box_min, birth_box_max = alive_pts.min(dim=0).values, alive_pts.max(dim=0).values
                birth_mean = float(torch.prod(torch.clamp(birth_box_max - birth_box_min, min=1.0e-6)).item() * density * kill_prob.item())

            n_birth = int(Poisson(rate=birth_mean).sample().item())
            if n_birth <= 0:
                continue

            n_birth = min(n_birth, int(free_idx.numel()))
            if n_birth == 0:
                continue

            birth_perm = torch.randperm(int(free_idx.numel()), device=spatial_coords.device)
            birth_idx = free_idx[birth_perm[:n_birth]]
            birth_coords = _sample_birth_coords(
                n_birth=n_birth,
                coord_dim=coord_dim,
                box_min=birth_box_min,
                box_max=birth_box_max,
                device=spatial_coords.device,
                dtype=spatial_coords.dtype,
                disk_radius=radius,
            )

            noisy_coords[i, birth_idx] = birth_coords.to(noisy_coords.dtype)
            noisy_alive[i, birth_idx] = True
            born_mask[i, birth_idx] = True

        return noisy_coords, noisy_alive, born_mask

    def prior_sampling(self, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
        """Sample terminal prior values from an exponential distribution."""
        rate = 1.0 / max(self.birth_time_scale, 1.0e-6)
        rate_tensor = torch.full(shape, rate, device=device)
        return Exponential(rate_tensor).sample()

class FixedStepBernoulliPoissonNoising(BaseNoisingProcess):
    """Fixed-N-step birth-death noising without time-based scheduling.

    This class applies ``N`` transitions where ``N`` is provided by ``t``
    (interpreted as a step count). At each step:

    1. Death: each alive event dies independently with Bernoulli probability
       ``kill_probability``.
    2. Birth: draw births from ``Poisson(birth_rate * capacity)`` where
       ``capacity`` is the number of free valid slots, then place births in
       randomly selected free slots.

    This process intentionally does not use ``dt``; ``t`` is interpreted as
    the number of noising transitions.

    The main difference with the previous class is that this one applies a fixed number 
    of discrete birth-death steps, rather than using time-based schedules. 
    This allows for a more direct interpretation of the noise level as 
    the number of corruption steps applied to the sequence, 
    which can be useful for certain training objectives or analysis.
    At each step k, death are determined by sampling from a Bernoulli distribution with a fixed kill probability,
    and births are determined by sampling from a Poisson distribution with a fixed birth rate scaled by the number of available free slots.
    """

    def __init__(
        self,
        kill_probability: float = 0.25,
        birth_rate: float = 0.15,
        birth_time_scale: float = 1.0,
        num_steps: int = 8,
        birth_coord_min: tuple[float, float] | None = None,
        birth_coord_max: tuple[float, float] | None = None,
        eps: float = 1.0e-4,
    ) -> None:
        self.kill_probability = float(torch.clamp(torch.tensor(kill_probability), min=0.0, max=1.0).item())
        self.birth_rate = max(float(birth_rate), 0.0)
        self.birth_time_scale = float(birth_time_scale)
        self.num_steps = max(int(num_steps), 1)
        self.birth_coord_min = birth_coord_min
        self.birth_coord_max = birth_coord_max
        self.eps = float(eps)

    def sample_time(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Sample integer-like step counts in ``[1, num_steps]`` as ``t``."""
        return torch.randint(1, self.num_steps + 1, (batch_size,), device=device, dtype=torch.int64).to(torch.float32)

    def _steps_from_t(self, t: torch.Tensor, batch_size: int, device: torch.device) -> torch.Tensor:
        """Interpret ``t`` as per-sample step counts (N), clamped to non-negative."""
        if t.numel() == 1 and batch_size > 1:
            t = t.expand(batch_size)
        steps = torch.round(t.to(device=device)).to(dtype=torch.int64)
        return torch.clamp(steps, min=0)

    def marginal_prob(
        self,
        clean_inter_arrivals: torch.Tensor,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return a coarse approximation of moments after N-step corruption.

        Here ``t`` is interpreted as per-sample step counts ``N``.
        """
        batch_size = clean_inter_arrivals.shape[0]
        steps = self._steps_from_t(t, batch_size=batch_size, device=clean_inter_arrivals.device).to(clean_inter_arrivals.dtype)
        steps = steps.unsqueeze(-1)

        survival = torch.pow(
            torch.full_like(steps, 1.0 - self.kill_probability),
            steps,
        )
        total_birth_rate = self.birth_rate * steps

        mean = survival * clean_inter_arrivals + total_birth_rate * self.birth_time_scale
        var = torch.clamp(
            survival * (1.0 - survival) * clean_inter_arrivals.pow(2)
            + total_birth_rate * (self.birth_time_scale**2),
            min=1.0e-5,
        )
        std = torch.sqrt(var)
        return mean, std

    def _resolve_birth_box(
        self,
        spatial_coords: torch.Tensor,
        valid_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.birth_coord_min is not None and self.birth_coord_max is not None:
            box_min = torch.tensor(self.birth_coord_min, device=spatial_coords.device, dtype=spatial_coords.dtype)
            box_max = torch.tensor(self.birth_coord_max, device=spatial_coords.device, dtype=spatial_coords.dtype)
            return box_min, box_max

        valid_coords = spatial_coords[valid_idx]
        return valid_coords.min(dim=0).values, valid_coords.max(dim=0).values

    def perturb(
        self,
        clean_inter_arrivals: torch.Tensor,
        t: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply N-step Bernoulli/Poisson corruption where ``N = t``."""

        #============================
        # Step 1: Interpret t as step counts and prepare for perturbation
        #============================
        batch_size, _ = clean_inter_arrivals.shape
        valid_mask = mask.bool()
        noisy = clean_inter_arrivals.clone()
        steps_per_sample = self._steps_from_t(t, batch_size=batch_size, device=noisy.device)
        max_steps = int(steps_per_sample.max().item())

        if max_steps == 0:
            noisy = noisy * valid_mask.float()
            target = (noisy - clean_inter_arrivals) * valid_mask.float()
            return noisy, target
        
        #============================
        # Step 2: Apply N-step corruption
        #============================

        for k in range(max_steps):
            for i in range(batch_size):
                if k >= int(steps_per_sample[i].item()):
                    continue

                # Identify valid indices for this sample (positions where perturbation can occur)
                alive_idx = torch.nonzero((noisy[i] > 0.0) & valid_mask[i], as_tuple=False).squeeze(-1)
                n_alive = int(alive_idx.numel())
                if n_alive > 0:
                    # Sample which alive events to kill using a Bernoulli distribution
                    kill_flags = torch.rand(n_alive, device=noisy.device) < self.kill_probability
                    kill_idx = alive_idx[kill_flags]
                    noisy[i, kill_idx] = 0.0

                # Sample how many events to birth using a Poisson distribution, scaled by the number of valid positions
                free_idx = torch.nonzero(valid_mask[i] & (noisy[i] <= 0.0), as_tuple=False).squeeze(-1)
                capacity = int(free_idx.numel())
                if capacity == 0:
                    continue

                # Sample number of births from a Poisson distribution, ensuring we don't exceed capacity
                n_birth = min(capacity, int(Poisson(rate=self.birth_rate * capacity).sample().item()))
                if n_birth == 0:
                    continue

                # Randomly select free slots to place the new births
                perm = torch.randperm(capacity, device=noisy.device)
                birth_idx = free_idx[perm[:n_birth]]
                # Sample inter-arrival times for the new births from an Exponential distribution
                birth_values = Exponential(
                    torch.full((n_birth,), 1.0 / max(self.birth_time_scale, 1.0e-6), device=noisy.device)
                ).sample()
                noisy[i, birth_idx] = birth_values.to(noisy.dtype)

        noisy = noisy * valid_mask.float()
        target = (noisy - clean_inter_arrivals) * valid_mask.float()
        return noisy, target

    def perturb_with_coords(
        self,
        clean_inter_arrivals: torch.Tensor,
        spatial_coords: torch.Tensor,
        mask: torch.Tensor,
        t: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply N-step corruption while updating coordinates for births.

        If ``t`` is provided, ``N = t`` per sample; otherwise ``N = num_steps``.
        """
        batch_size, _ = clean_inter_arrivals.shape
        valid_mask = mask.bool()
        noisy_inter = clean_inter_arrivals.clone()
        noisy_coords = spatial_coords.clone()
        alive_mask = (noisy_inter > 0.0) & valid_mask
        born_mask = torch.zeros_like(valid_mask)

        if t is None:
            steps_per_sample = torch.full(
                (batch_size,),
                self.num_steps,
                dtype=torch.int64,
                device=noisy_inter.device,
            )
        else:
            steps_per_sample = self._steps_from_t(t, batch_size=batch_size, device=noisy_inter.device)

        max_steps = int(steps_per_sample.max().item())
        if max_steps == 0:
            noisy_inter = noisy_inter * valid_mask.float()
            target = (noisy_inter - clean_inter_arrivals) * valid_mask.float()
            born_mask = born_mask & valid_mask
            return noisy_inter, target, noisy_coords, alive_mask, born_mask

        # Keep a fixed birth box per sample across all steps to avoid progressive
        # range collapse when many births are repeatedly resampled.
        birth_boxes: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * batch_size
        for i in range(batch_size):
            valid_idx = torch.nonzero(valid_mask[i], as_tuple=False).squeeze(-1)
            if int(valid_idx.numel()) == 0:
                continue
            birth_boxes[i] = self._resolve_birth_box(spatial_coords[i], valid_idx)

        for k in range(max_steps):
            for i in range(batch_size):
                if k >= int(steps_per_sample[i].item()):
                    continue

                valid_idx = torch.nonzero(valid_mask[i], as_tuple=False).squeeze(-1)
                if int(valid_idx.numel()) == 0:
                    continue

                alive_idx = torch.nonzero(alive_mask[i], as_tuple=False).squeeze(-1)
                n_alive = int(alive_idx.numel())
                if n_alive > 0:
                    kill_flags = torch.rand(n_alive, device=noisy_inter.device) < self.kill_probability
                    kill_idx = alive_idx[kill_flags]
                    noisy_inter[i, kill_idx] = 0.0
                    alive_mask[i, kill_idx] = False

                free_idx = torch.nonzero(valid_mask[i] & ~alive_mask[i], as_tuple=False).squeeze(-1)
                capacity = int(free_idx.numel())
                if capacity == 0:
                    continue

                n_birth = min(capacity, int(Poisson(rate=self.birth_rate * capacity).sample().item()))
                if n_birth == 0:
                    continue

                perm = torch.randperm(capacity, device=noisy_inter.device)
                birth_idx = free_idx[perm[:n_birth]]

                birth_inter = Exponential(
                    torch.full((n_birth,), 1.0 / max(self.birth_time_scale, 1.0e-6), device=noisy_inter.device)
                ).sample()
                box = birth_boxes[i]
                if box is None:
                    continue
                box_min, box_max = box
                birth_coords = _sample_birth_coords(
                    n_birth=n_birth,
                    coord_dim=noisy_coords.shape[-1],
                    box_min=box_min,
                    box_max=box_max,
                    device=noisy_coords.device,
                    dtype=noisy_coords.dtype,
                )

                noisy_inter[i, birth_idx] = birth_inter.to(noisy_inter.dtype)
                noisy_coords[i, birth_idx] = birth_coords.to(noisy_coords.dtype)
                alive_mask[i, birth_idx] = True
                born_mask[i, birth_idx] = True

        noisy_inter = noisy_inter * valid_mask.float()
        target = (noisy_inter - clean_inter_arrivals) * valid_mask.float()
        born_mask = born_mask & valid_mask
        return noisy_inter, target, noisy_coords, alive_mask, born_mask

    def prior_sampling(self, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
        """Sample from the terminal prior (exponential distribution)."""
        rate = 1.0 / max(self.birth_time_scale, 1.0e-6)
        return Exponential(torch.full(shape, rate, device=device)).sample()
