Configuration
=============

RSL-RL is configured with a dictionary that is passed to RSL-RL's runner during initialization. The dictionary is
usually read from a YAML file or constructed from Python dataclasses, such as in 
`Isaac Lab <https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab_rl/isaaclab_rl/rsl_rl/rl_cfg.py>`__. 
It is nested to reflect the structure of the library, and follows this pattern:

.. figure:: ../_static/rsl_rl_config_light.svg
   :width: 100%
   :align: center
   :class: light-only


.. figure:: ../_static/rsl_rl_config_dark.svg
   :width: 100%
   :align: center
   :class: dark-only

The top level represents the runner configuration, which is composed of general settings and configuration dictionaries
for the algorithm (e.g. PPO), as well as for the models used by the algorithm (e.g. actor and critic). The algorithm 
dictionary contains the parameters of the algorithm, and may contain one or more configuration dictionaries for 
extensions. The model dictionaries contain the parameters of the models, and may contain a configuration dictionary for 
a distribution. 

In the following sections, we list the available settings for each configuration component, provide a minimal
:ref:`example configuration in YAML format <example-configuration>`, and explain how
:ref:`observations are configured <observation-configuration>`.

.. _runner-configuration:

Runner Configuration
--------------------

RSL-RL's :class:`~rsl_rl.runners.on_policy_runner.OnPolicyRunner` and 
:class:`~rsl_rl.runners.off_policy_runner.OffPolicyRunner` share the same configuration keys, which are listed below.

OnPolicyRunner & OffPolicyRunner
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :class: no-wrap-type-column

   * - Key
     - Type
     - Default
     - Description
   * - ``obs_groups``
     - dict[str, list[str]]
     - required
     - Mapping from observation sets to observation groups coming from the environment. See :ref:`here
       <observation-configuration>` for more details.
   * - ``num_steps_per_env``
     - int
     - required
     - Number of environment steps collected per iteration.
   * - ``save_interval``
     - int
     - required
     - Number of iterations between checkpoints.
   * - ``run_name``
     - str
     - missing
     - Optional run label shown in the console output.
   * - ``check_for_nan``
     - bool
     - ``True``
     - Whether to check for NaN or Inf values coming from the environment.
   * - ``torch_compile_mode``
     - str | None
     - ``None``
     - Compile mode for the PyTorch models to accelerate training.
       Valid values: ``None``, ``"default"``, ``"max-autotune-no-cudagraphs"``.
   * - ``logger``
     - str | dict
     - ``"tensorboard"``
     - Logging writer configuration. The plain strings ``"wandb"`` and ``"neptune"`` are 
       still accepted but deprecated.
   * - ``wandb_project``
     - str
     - --
     - Deprecated. Pass ``project_name`` inside the ``logger`` configuration instead.
   * - ``neptune_project``
     - str
     - --
     - Deprecated. Pass ``project_name`` inside the ``logger`` configuration instead.
   * - ``algorithm``
     - dict
     - required
     - RL algorithm configuration.
   * - ``actor``
     - dict
     - required
     - Actor model configuration.
   * - ``critic``
     - dict
     - required
     - Critic model configuration.

DistillationRunner
^^^^^^^^^^^^^^^^^^

For the :class:`~rsl_rl.runners.distillation_runner.DistillationRunner`, the ``actor`` and ``critic`` keys are simply
replaced by ``student`` and ``teacher`` keys, respectively:

.. list-table::
   :header-rows: 1
   :class: no-wrap-type-column

   * - Key
     - Type
     - Default
     - Description
   * - ...
     - ...
     - ...
     - ...
   * - ``student``
     - dict
     - required
     - Student model configuration.
   * - ``teacher``
     - dict
     - required
     - Teacher model configuration.

Logger
^^^^^^
The ``logger`` key of the runner configuration defines the logging writer used to log training metrics and other
information during training. RSL-RL supports TensorBoard, Weights & Biases, and Neptune out of the box. While
TensorBoard does not require any configuration and is set using the plain string ``"tensorboard"``, the other logging
backends are configured by passing a dictionary with the following keys:

.. list-table::
   :header-rows: 1
   :class: no-wrap-type-column

   * - Key
     - Type
     - Default
     - Description
   * - ``class_name``
     - str
     - required
     - Logger class name. Valid values: ``"WandbLogWriter"``, ``"NeptuneLogWriter"``.
   * - ``project_name``
     - str
     - required
     - Name of the project.


Algorithm Configuration
-----------------------

RSL-RL implements :class:`~rsl_rl.algorithms.ppo.PPO`, :class:`~rsl_rl.algorithms.sac.SAC`, 
and :class:`~rsl_rl.algorithms.distillation.Distillation`. Each algorithm has its own configuration listed below.

PPO
^^^

.. list-table::
   :header-rows: 1
   :class: no-wrap-type-column

   * - Key
     - Type
     - Default
     - Description
   * - ``class_name``
     - str
     - required
     - Algorithm class name. Valid values: ``"PPO"``.
   * - ``optimizer``
     - str
     - ``"adam"``
     - Optimizer used for policy/value updates. Valid values: see :func:`~rsl_rl.utils.utils.resolve_optimizer`.
   * - ``learning_rate``
     - float
     - ``0.001``
     - Optimizer learning rate.
   * - ``num_learning_epochs``
     - int
     - ``5``
     - Number of optimization epochs per iteration.
   * - ``num_mini_batches``
     - int
     - ``4``
     - Number of mini-batches per iteration.
   * - ``schedule``
     - str
     - ``"adaptive"``
     - Learning-rate schedule. Valid values: ``"adaptive"``, ``"fixed"``.
   * - ``value_loss_coef``
     - float
     - ``1.0``
     - Coefficient for the value-function loss.
   * - ``clip_param``
     - float
     - ``0.2``
     - PPO clipping parameter for surrogate/value clipping.
   * - ``use_clipped_value_loss``
     - bool
     - ``True``
     - Whether to clip the value loss.
   * - ``desired_kl``
     - float
     - ``0.01``
     - Target KL divergence used by the adaptive learning-rate schedule.
   * - ``entropy_coef``
     - float
     - ``0.01``
     - Entropy regularization coefficient.
   * - ``gamma``
     - float
     - ``0.99``
     - Discount factor.
   * - ``lam``
     - float
     - ``0.95``
     - GAE lambda parameter.
   * - ``max_grad_norm``
     - float
     - ``1.0``
     - Maximum gradient norm for gradient clipping.
   * - ``normalize_advantage_per_mini_batch``
     - bool
     - ``False``
     - Whether to normalize advantages for each mini-batch instead of across the entire rollout.
   * - ``use_mixed_precision``
     - bool
     - ``False``
     - Whether to run the forward pass and loss computation in bfloat16 autocast. Backward, gradient clipping, and
       the optimizer step always stay in fp32.
   * - ``share_cnn_encoders``
     - bool
     - ``False``
     - Whether to share the CNN networks between actor and critic in case
       the :class:`~rsl_rl.models.cnn_model.CNNModel` is used.
   * - ``rnd_cfg``
     - dict | None
     - ``None``
     - Optional RND extension configuration.
   * - ``symmetry_cfg``
     - dict | None
     - ``None``
     - Optional symmetry extension configuration.
   * - ``grad_reduce_bucket_mb``
     - float
     - ``25``
     - Maximum size, in megabytes, of a single packed gradient buffer used when reducing gradients
       across GPUs during multi-GPU training. Matches Torch's
       :class:`DistributedDataParallel` default ``bucket_cap_mb``.

SAC
^^^
.. note::
   SAC requires :class:`~rsl_rl.models.mlp_model.QMLPModel` or :class:`~rsl_rl.models.cnn_model.QCNNModel` critics and
   an actor with a :class:`~rsl_rl.modules.distribution.SquashedGaussianDistribution`. We recommend using
   :class:`~rsl_rl.modules.mlp.ResidualMLP` networks for the actor and critics, selected through the model's
   ``network_cfg`` as described in :ref:`Model Configuration <model-configuration>`. Recurrent actors and critics are
   not supported.

.. list-table::
   :header-rows: 1
   :class: no-wrap-type-column

   * - Key
     - Type
     - Default
     - Description
   * - ``class_name``
     - str
     - required
     - Algorithm class name. Valid values: ``"SAC"``.
   * - ``num_critics``
     - int
     - ``2``
     - Number of state-action critics. 
   * - ``replay_buffer_capacity``
     - int
     - ``10000000``
     - Number of transitions that can be stored in the replay buffer per GPU.
   * - ``max_replay_memory_fraction``
     - float | None
     - ``None``
     - Maximum fraction of free GPU memory used for the replay buffer.
   * - ``num_updates``
     - int
     - ``16``
     - Number of optimization steps per iteration.
   * - ``batch_size``
     - int
     - ``2048``
     - Number of transitions sampled per optimization step per GPU.
   * - ``num_return_steps``
     - int
     - ``3``
     - Maximum number of environment steps used to compute return targets.
   * - ``gamma``
     - float
     - ``0.98``
     - Discount factor.
   * - ``tau``
     - float
     - ``0.01``
     - Interpolation factor for updating the target critics.
   * - ``actor_update_interval``
     - int
     - ``2``
     - Number of critic updates per actor update.
   * - ``num_warmup_transitions``
     - int
     - ``100000``
     - Minimum number of transitions in the replay buffer per GPU before optimization starts.
   * - ``actor_learning_rate``
     - float
     - ``0.0003``
     - Optimizer learning rate for the actor.
   * - ``critic_learning_rate``
     - float
     - ``0.0003``
     - Optimizer learning rate for the critics.
   * - ``alpha_learning_rate``
     - float
     - ``0.0003``
     - Optimizer learning rate for the entropy temperature.
   * - ``max_grad_norm``
     - float | None
     - ``None``
     - Maximum gradient norm for gradient clipping of the actor and critics.
   * - ``optimizer``
     - str
     - ``"adam"``
     - Optimizer used for actor and critic updates. Valid values: see :func:`~rsl_rl.utils.utils.resolve_optimizer`.
       The entropy temperature uses Adam.
   * - ``weight_decay``
     - float
     - ``0.0``
     - Weight decay for the actor and critic optimizers.
   * - ``init_alpha``
     - float
     - ``0.01``
     - Initial entropy temperature.
   * - ``target_entropy``
     - float | None
     - ``None``
     - Target policy entropy. If ``None``, the target is computed from ``target_entropy_std`` when provided, or set to
       the negative action dimension.
   * - ``target_entropy_std``
     - float | None
     - ``0.15``
     - Gaussian standard deviation used to compute the target entropy. Only used if ``target_entropy`` is ``None``.
   * - ``critic_loss_type``
     - str
     - ``"categorical"``
     - Loss used for critic updates. Valid values: ``"mse"``, ``"categorical"``.
   * - ``num_bins``
     - int
     - ``101``
     - Number of bins for categorical critics. Only used if ``critic_loss_type`` is ``"categorical"``.
   * - ``value_range``
     - tuple[float, float]
     - ``(-5.0, 5.0)``
     - Minimum and maximum values represented by categorical critics. Only used if ``critic_loss_type`` is
       ``"categorical"``.
   * - ``reward_normalization``
     - bool
     - ``True``
     - Whether to normalize rewards using statistics of discounted returns.
   * - ``reward_normalization_max_return``
     - float
     - ``5.0``
     - Maximum absolute value of tracked discounted returns after reward normalization. Only used if 
       ``reward_normalization`` is ``True``.
   * - ``exploration_type``
     - str
     - ``"held"``
     - Exploration noise. Valid values: ``"gaussian"`` (resampled each step), ``"held"`` (reused across multiple steps).
   * - ``noise_repeat_exponent``
     - float
     - ``2.0``
     - Exponent of the power-law distribution for noise repetition counts. Only used if ``exploration_type`` is
       ``"held"``.
   * - ``max_noise_repeat_steps``
     - int
     - ``16``
     - Maximum number of environment steps for which exploration noise is held. Only used if ``exploration_type`` is
       ``"held"``.
   * - ``learning_rate_schedule``
     - str
     - ``"constant"``
     - Learning-rate schedule. Valid values: ``"constant"``, ``"cosine"``.
   * - ``final_learning_rate_ratio``
     - float
     - ``0.5``
     - Final learning rate as a fraction of the initial learning rate. Only used if ``learning_rate_schedule`` is
       ``"cosine"``.
   * - ``num_schedule_updates``
     - int | None
     - ``None``
     - Number of optimization steps over which the cosine schedule runs. Required if ``learning_rate_schedule`` is
       ``"cosine"``.
   * - ``use_mixed_precision``
     - bool
     - ``False``
     - Whether to run the forward pass and loss computation in bfloat16 autocast. Backward, gradient clipping, and
       the optimizer step always stay in fp32.
   * - ``use_cuda_graph``
     - bool
     - ``False``
     - Whether to capture optimization steps in CUDA graphs.
   * - ``symmetry_cfg``
     - dict | None
     - ``None``
     - Optional symmetry extension configuration.
   * - ``grad_reduce_bucket_mb``
     - float
     - ``25``
     - Maximum size, in megabytes, of a single packed gradient buffer used when reducing gradients
       across GPUs during multi-GPU training. Matches
       :class:`torch.nn.parallel.DistributedDataParallel`'s default ``bucket_cap_mb``.

Distillation
^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :class: no-wrap-type-column

   * - Key
     - Type
     - Default
     - Description
   * - ``class_name``
     - str
     - required
     - Algorithm class name. Valid values: ``"Distillation"``.
   * - ``optimizer``
     - str
     - ``"adam"``
     - Optimizer used for student updates. Valid values: see :func:`~rsl_rl.utils.utils.resolve_optimizer`.
   * - ``learning_rate``
     - float
     - ``1e-3``
     - Optimizer learning rate.
   * - ``num_learning_epochs``
     - int
     - ``1``
     - Number of optimization epochs per iteration.
   * - ``gradient_length``
     - int
     - ``15``
     - Gradient backpropagation length.
   * - ``max_grad_norm``
     - float | None
     - ``None``
     - Maximum gradient norm for gradient clipping.
   * - ``loss_type``
     - str
     - ``"mse"``
     - Loss type. Valid values: ``"mse"``, ``"huber"``.
   * - ``use_mixed_precision``
     - bool
     - ``False``
     - Whether to run the forward pass and loss computation in bfloat16 autocast. Backward, gradient clipping, and
       the optimizer step always stay in fp32.
   * - ``grad_reduce_bucket_mb``
     - float
     - ``25``
     - Maximum size, in megabytes, of a single packed gradient buffer used when reducing gradients
       across GPUs during multi-GPU training. Matches
       :class:`torch.nn.parallel.DistributedDataParallel`'s default ``bucket_cap_mb``.


.. _model-configuration:

Model Configuration
-------------------

Different algorithms use models for different purposes. For example, :class:`~rsl_rl.algorithms.ppo.PPO` uses an actor
and a critic, while :class:`~rsl_rl.algorithms.distillation.Distillation` uses a student and a teacher. Even though
their function may differ, algorithms can generally use the same underlying model classes. Available models include
:class:`~rsl_rl.models.mlp_model.MLPModel`, :class:`~rsl_rl.models.rnn_model.RNNModel`,
:class:`~rsl_rl.models.cnn_model.CNNModel`, :class:`~rsl_rl.models.mlp_model.QMLPModel`, and
:class:`~rsl_rl.models.cnn_model.QCNNModel`.

MLPModel
^^^^^^^^

.. list-table::
   :header-rows: 1
   :class: no-wrap-type-column

   * - Key
     - Type
     - Default
     - Description
   * - ``class_name``
     - str
     - required
     - Model class name. Valid values: ``"MLPModel"``.
   * - ``hidden_dims``
     - tuple[int] | list[int]
     - ``[256, 256, 256]``
     - Hidden dimensions of the MLP.
   * - ``activation``
     - str
     - ``"elu"``
     - Activation function of the MLP. Valid values: see :func:`~rsl_rl.utils.utils.resolve_nn_activation`.
   * - ``obs_normalization``
     - bool
     - ``False``
     - Whether to normalize the observations before passing them to the MLP.
   * - ``network_cfg``
     - dict | None
     - ``None``
     - Optional network configuration. If provided, the default MLP is replaced by the configured network, and
       ``hidden_dims`` and ``activation`` are ignored.
   * - ``distribution_cfg``
     - dict | None
     - ``None``
     - Optional output distribution configuration. If provided, the model can output stochastic values sampled from 
       the specified distribution.

The ``network_cfg`` dictionary contains the network's ``class_name`` and configuration parameters. For
:class:`~rsl_rl.models.rnn_model.RNNModel` and :class:`~rsl_rl.models.cnn_model.CNNModel`, it replaces the MLP after the
recurrent network or CNN encoders. To use the :class:`~rsl_rl.modules.mlp.ResidualMLP`, configure the following
parameters:

.. list-table::
   :header-rows: 1
   :class: no-wrap-type-column

   * - Key
     - Type
     - Default
     - Description
   * - ``class_name``
     - str
     - required
     - Network class name. Valid values: ``"ResidualMLP"``.
   * - ``hidden_dim``
     - int
     - ``256``
     - Hidden dimension of the residual network.
   * - ``num_blocks``
     - int
     - ``2``
     - Number of residual blocks.
   * - ``expansion``
     - int
     - ``4``
     - Expansion factor for the hidden dimension within each residual block.
   * - ``batch_norm_momentum``
     - float
     - ``0.01``
     - Momentum for the running statistics of batch normalization.

The :class:`~rsl_rl.modules.mlp.ResidualMLP` requires :meth:`~rsl_rl.modules.mlp.ResidualMLP.normalize_parameters` to be 
called after each optimizer step. Currently, only :class:`~rsl_rl.algorithms.sac.SAC` performs this normalization.

RNNModel
^^^^^^^^

The :class:`~rsl_rl.models.rnn_model.RNNModel` inherits from the :class:`~rsl_rl.models.mlp_model.MLPModel` and shares
the same configuration keys, with the addition of the following keys:

.. list-table::
   :header-rows: 1
   :class: no-wrap-type-column

   * - Key
     - Type
     - Default
     - Description
   * - ``class_name``
     - str
     - required
     - Model class name. Valid values: ``"RNNModel"``.
   * - ...
     - ...
     - ...
     - ...
   * - ``rnn_type``
     - str
     - ``"lstm"``
     - Type of RNN network. Valid values: ``"lstm"``, ``"gru"``.
   * - ``rnn_hidden_dim``
     - int
     - ``256``
     - Hidden dimension of the RNN.
   * - ``rnn_num_layers``
     - int
     - ``1``
     - Number of RNN layers.
  
CNNModel
^^^^^^^^

The :class:`~rsl_rl.models.cnn_model.CNNModel` inherits from the :class:`~rsl_rl.models.mlp_model.MLPModel` and shares
the same configuration keys, with the addition of the following keys:

.. list-table::
   :header-rows: 1
   :class: no-wrap-type-column

   * - Key
     - Type
     - Default
     - Description
   * - ``class_name``
     - str
     - required
     - Model class name. Valid values: ``"CNNModel"``.
   * - ...
     - ...
     - ...
     - ...
   * - ``cnn_cfg``
     - dict[str, dict] | dict[str, Any] | None
     - ``None``
     - Configuration of the CNN encoder(s).

Instead of directly passing the CNN parameters to the :class:`~rsl_rl.models.cnn_model.CNNModel` (similar to how it is 
done for the :class:`~rsl_rl.models.mlp_model.MLPModel` and :class:`~rsl_rl.models.rnn_model.RNNModel`), the parameters 
are grouped in a dictionary ``cnn_cfg``. This enables passing multiple CNN configurations for different observations 
(e.g. different cameras). If only one CNN is needed or all CNNs have the same configuration, the dictionary may directly 
contain the CNN parameters. If multiple CNNs with different configurations are needed, the dictionary must contain a 
dictionary for each CNN configuration, with the key being the observation the configuration applies to. The 
:class:`~rsl_rl.models.cnn_model.CNNModel` will then create CNNs based on the provided configurations. A CNN
configuration includes the following parameters:

.. list-table::
   :header-rows: 1
   :class: no-wrap-type-column

   * - Key
     - Type
     - Default
     - Description
   * - ``output_channels``
     - tuple[int] | list[int]
     - required
     - Output channels for each convolutional layer.
   * - ``kernel_size``
     - int | tuple[int] | list[int]
     - required
     - Kernel size for each convolutional layer or a single kernel size for all layers.
   * - ``stride``
     - int | tuple[int] | list[int]
     - ``1``
     - Stride for each convolutional layer or a single stride for all layers.
   * - ``dilation``
     - int | tuple[int] | list[int]
     - ``1``
     - Dilation for each convolutional layer or a single dilation for all layers.
   * - ``padding``
     - str
     - ``"none"``
     - Padding type to use. Valid values: ``"none"``, ``"zeros"``, ``"reflect"``, ``"replicate"``, ``"circular"``.
   * - ``norm``
     - str | tuple[str] | list[str]
     - ``"none"``
     - Normalization type for each convolutional layer or a single normalization type for all layers. Valid values: 
       ``"none"``, ``"batch"``, ``"layer"``.
   * - ``activation``
     - str
     - ``"elu"``
     - Activation function to use. Valid values: see :func:`~rsl_rl.utils.utils.resolve_nn_activation`.
   * - ``max_pool``
     - bool | tuple[bool] | list[bool]
     - ``False``
     - Whether to apply max pooling after each convolutional layer or a single boolean for all layers.
   * - ``global_pool``
     - str
     - ``"none"``
     - Global pooling type to apply at the end. Valid values: ``"none"``, ``"max"``, ``"avg"``.
   * - ``flatten``
     - bool
     - ``True``
     - Whether to flatten the output tensor.

QMLPModel
^^^^^^^^^

The :class:`~rsl_rl.models.mlp_model.QMLPModel` inherits from the :class:`~rsl_rl.models.mlp_model.MLPModel` and shares
the same configuration keys, except that ``distribution_cfg`` must be ``None``.

.. list-table::
   :header-rows: 1
   :class: no-wrap-type-column

   * - Key
     - Type
     - Default
     - Description
   * - ``class_name``
     - str
     - required
     - Model class name. Valid values: ``"QMLPModel"``.
   * - ...
     - ...
     - ...
     - ...


QCNNModel
^^^^^^^^^

The :class:`~rsl_rl.models.cnn_model.QCNNModel` inherits from the :class:`~rsl_rl.models.cnn_model.CNNModel` and shares
the same configuration keys, except that ``distribution_cfg`` must be ``None``.

.. list-table::
   :header-rows: 1
   :class: no-wrap-type-column

   * - Key
     - Type
     - Default
     - Description
   * - ``class_name``
     - str
     - required
     - Model class name. Valid values: ``"QCNNModel"``.
   * - ...
     - ...
     - ...
     - ...


Distribution Configuration
--------------------------

RSL-RL provides the following distributions for stochastic model outputs:
:class:`~rsl_rl.modules.distribution.GaussianDistribution`,
:class:`~rsl_rl.modules.distribution.HeteroscedasticGaussianDistribution` with state-dependent standard deviation,
:class:`~rsl_rl.modules.distribution.SquashedGaussianDistribution` for tanh-bounded Gaussian actions, and
:class:`~rsl_rl.modules.distribution.BetaDistribution` for naturally bounded action spaces.


GaussianDistribution
^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :class: no-wrap-type-column

   * - Key
     - Type
     - Default
     - Description
   * - ``class_name``
     - str
     - required
     - Distribution class name. Valid values: ``"GaussianDistribution"``.
   * - ``init_std``
     - float
     - ``1.0``
     - Initial standard deviation for all dimensions.
   * - ``std_range``
     - tuple[float, float]
     - ``(1e-6, 1e6)``
     - Minimum and maximum allowed values for the standard deviation for numerical stability.
   * - ``std_type``
     - str
     - ``"scalar"``
     - Whether the standard deviation is stored directly or in log-space. Valid values: ``"scalar"``, ``"log"``.
   * - ``learn_std``
     - bool
     - ``True``
     - Whether the standard deviation is learnable or fixed.

HeteroscedasticGaussianDistribution
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :class: no-wrap-type-column

   * - Key
     - Type
     - Default
     - Description
   * - ``class_name``
     - str
     - required
     - Distribution class name. Valid values: ``"HeteroscedasticGaussianDistribution"``.
   * - ``init_std``
     - float
     - ``1.0``
     - Initial standard deviation (used to initialize the std head bias).
   * - ``std_range``
     - tuple[float, float]
     - ``(1e-6, 1e6)``
     - Minimum and maximum allowed values for the standard deviation for numerical stability.
   * - ``std_type``
     - str
     - ``"scalar"``
     - Whether the standard deviation is stored directly or in log-space. Valid values: ``"scalar"``, ``"log"``.

SquashedGaussianDistribution
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :class: no-wrap-type-column

   * - Key
     - Type
     - Default
     - Description
   * - ``class_name``
     - str
     - required
     - Distribution class name. Valid values: ``"SquashedGaussianDistribution"``.
   * - ``init_std``
     - float | None
     - ``None``
     - Initial standard deviation before squashing (used to initialize the standard deviation head). ``None`` uses the
       network's default initialization.
   * - ``std_range``
     - tuple[float, float]
     - ``(math.exp(-5.0), math.exp(2.0))``
     - Minimum and maximum standard deviation of the Gaussian before applying the tanh function.
   * - ``action_range``
     - tuple[float | list, float | list]
     - ``(-1.0, 1.0)``
     - Interval ``(min, max)`` to which squashed samples are linearly rescaled. Each bound can be a scalar or a list
       with one value per action dimension.

BetaDistribution
^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :class: no-wrap-type-column

   * - Key
     - Type
     - Default
     - Description
   * - ``class_name``
     - str
     - required
     - Distribution class name. Valid values: ``"BetaDistribution"``.
   * - ``action_range``
     - tuple[float, float]
     - ``(-1.0, 1.0)``
     - Interval ``(min, max)`` to which samples are linearly rescaled. The Beta distribution naturally produces samples
       in ``[0, 1]``, which are rescaled to this range.


Extension Configuration
-----------------------

:class:`~rsl_rl.extensions.rnd.RandomNetworkDistillation` is compatible with :class:`~rsl_rl.algorithms.ppo.PPO`, and
:class:`~rsl_rl.extensions.symmetry.Symmetry` is compatible with :class:`~rsl_rl.algorithms.ppo.PPO` and
:class:`~rsl_rl.algorithms.sac.SAC`. The configuration keys for both extensions are listed below.

Random Network Distillation
^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :class: no-wrap-type-column

   * - Key
     - Type
     - Default
     - Description
   * - ``num_outputs``
     - int
     - required
     - Number of outputs of the RND networks.
   * - ``predictor_hidden_dims``
     - tuple[int] | list[int]
     - required
     - Hidden dimensions of the RND predictor network.
   * - ``target_hidden_dims``
     - tuple[int] | list[int]
     - required
     - Hidden dimensions of the RND target network.
   * - ``activation``
     - str
     - ``"elu"``
     - Activation function for the RND networks. Valid values: see :func:`~rsl_rl.utils.utils.resolve_nn_activation`.
   * - ``state_normalization``
     - bool
     - ``False``
     - Whether to normalize the RND state.
   * - ``reward_normalization``
     - bool
     - ``False``
     - Whether to normalize the RND reward.
   * - ``weight``
     - float
     - ``0.0``
     - Initial weight of the RND reward.
   * - ``weight_schedule``
     - dict | None
     - ``None``
     - Weight schedule for the RND reward. Valid values: see :class:`~rsl_rl.extensions.rnd.RandomNetworkDistillation`.
   * - ``learning_rate``
     - float
     - ``0.001``
     - Learning rate for the RND optimizer.

Symmetry Augmentation
^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :class: no-wrap-type-column

   * - Key
     - Type
     - Default
     - Description
   * - ``use_data_augmentation``
     - bool
     - required
     - Whether to add symmetric trajectories to the batch.
   * - ``data_augmentation_func``
     - str | callable | None
     - required
     - Function to generate symmetric trajectories. Resolved using :func:`~rsl_rl.utils.utils.resolve_callable`.
   * - ``use_mirror_loss``
     - bool
     - required
     - Whether to add a symmetry loss term to the loss function.
   * - ``mirror_loss_coeff``
     - float
     - required
     - Coefficient for the symmetry loss.

.. _example-configuration:

Example Configuration
---------------------

While the previous sections cover many configuration options, only a few are needed to start training. The following
examples provide minimal configurations for :class:`~rsl_rl.algorithms.ppo.PPO`, :class:`~rsl_rl.algorithms.sac.SAC`,
and :class:`~rsl_rl.algorithms.distillation.Distillation`.

PPO
^^^

Use :class:`~rsl_rl.runners.on_policy_runner.OnPolicyRunner` with the following configuration:

.. code-block:: yaml

   runner:
     num_steps_per_env: 24
     obs_groups: {"actor": ["policy"], "critic": ["policy", "privileged"]}
     save_interval: 100
     algorithm:
       class_name: PPO
     actor:
       class_name: MLPModel
       distribution_cfg:
         class_name: GaussianDistribution
     critic:
       class_name: MLPModel

SAC
^^^

Use :class:`~rsl_rl.runners.off_policy_runner.OffPolicyRunner` with a squashed Gaussian actor and state-action critics:

.. code-block:: yaml

   runner:
     num_steps_per_env: 8
     obs_groups: {"actor": ["policy"], "critic": ["policy", "privileged"]}
     save_interval: 100
     algorithm:
       class_name: SAC
     actor:
       class_name: MLPModel
       network_cfg:
         class_name: ResidualMLP
       distribution_cfg:
         class_name: SquashedGaussianDistribution
     critic:
       class_name: QMLPModel
       network_cfg:
         class_name: ResidualMLP

Distillation
^^^^^^^^^^^^

Use :class:`~rsl_rl.runners.distillation_runner.DistillationRunner`. The teacher's model configuration and input
observation groups must match the policy being distilled. This example matches the actor in the PPO example above:

.. code-block:: yaml

   runner:
     num_steps_per_env: 60
     obs_groups: {"student": ["policy"], "teacher": ["policy"]}
     save_interval: 100
     algorithm:
       class_name: Distillation
     student:
       class_name: MLPModel
       distribution_cfg:
         class_name: GaussianDistribution
     teacher:
       class_name: MLPModel
       distribution_cfg:
         class_name: GaussianDistribution

.. _observation-configuration:

Observation Configuration
-------------------------

RSL-RL expects the :func:`~rsl_rl.env.vec_env.VecEnv.step` method of the environment to return observations as a 
:class:`~tensordict.tensordict.TensorDict`. This dictionary contains one or more tensors with observation data, referred 
to as *observation groups* in RSL-RL and Isaac Lab.

The ``obs_groups`` dictionary of the :ref:`runner configuration <runner-configuration>` defines which observation groups
are used for which purpose. Each purpose defines its own *observation set*, which is simply a list of observation 
groups. In other words, the ``obs_groups`` dictionary maps from *observation sets* to lists of *observation groups*.

As the above definition is quite abstract, let's consider a simple example for a
:class:`~rsl_rl.algorithms.ppo.PPO` training. The :func:`~rsl_rl.env.vec_env.VecEnv.step` method of our environment 
might return the following observations:

.. code-block:: python

  obs = TensorDict(
    {
      "policy": torch.tensor([1.0, 2.0, 3.0]), # available during robot deployment
      "privileged": torch.tensor([4.0, 5.0, 6.0]), # only available during training
    }
  )

Let's assume the "policy" observation group is meant for both actor and critic. The "privileged" observation group is 
only available during training and therefore cannot be used by the actor model, but may still improve learning 
performance when passed to the critic. Thus, the ``obs_groups`` dictionary would be configured as follows:

.. code-block:: yaml

   obs_groups: {"actor": ["policy"], "critic": ["policy", "privileged"]}

With this configuration, the actor would receive the "policy" tensor as input, while the critic would receive both the 
"policy" and the "privileged" tensor as input. 

Depending on the algorithm and extensions used, RSL-RL expects different observation sets to be present in the 
``obs_groups`` dictionary. Currently, the following observation sets may be required, depending on the configuration:

.. list-table::
   :header-rows: 1
   :class: no-wrap-type-column

   * - Key
     - Description
   * - ``actor``
     - Observations used as input to the actor model.
   * - ``critic``
     - Observations used as input to the critic model.
   * - ``student``
     - Observations used as input to the student model.
   * - ``teacher``
     - Observations used as input to the teacher model.
   * - ``rnd_state``
     - Observations used as input to the RND extension.

Incomplete or incorrect configurations are handled in :func:`~rsl_rl.utils.utils.resolve_obs_groups`, which provides 
detailed information on how errors are resolved.


Mirror-equivariant models
-------------------------

For a task with left-right reflection symmetry, set each model's
``equivariance_cfg`` to describe how its observations and actions transform.
The network shares parameters across mirror pairs. The algorithm's
``symmetry_cfg`` independently controls data augmentation and mirror loss.
Leave that extension disabled for recurrent PPO.

For example, suppose a policy frame contains two coordinates exchanged by
reflection, a lateral velocity that changes sign and an invariant height.
The following configuration uses two frames in chronological order, two
actions that exchange and change sign, and a privileged scalar for the critic.

.. code-block:: python

   from rsl_rl.modules import MirrorSpec

   frame = MirrorSpec.concat(
       MirrorSpec.paired(2),
       MirrorSpec.signed_permutation([0], [-1]),
       MirrorSpec.identity(1),
   )
   reflection = {
       "observations": {
           "policy": frame.repeat(2).to_dict(),
           "privileged": MirrorSpec.identity(1).to_dict(),
       },
       "actions": MirrorSpec.signed_permutation([1, 0], [-1, -1]).to_dict(),
   }
   obs_groups = {"actor": ["policy"], "critic": ["policy", "privileged"]}
   common = {
       "equivariance_cfg": reflection,
       "hidden_dims": [128, 64],
       "activation": "elu",
       "obs_normalization": True,
   }
   actor = {
       **common,
       "class_name": "SEMLPModel",
       "distribution_cfg": {"class_name": "SEGaussianDistribution", "init_std": 1.0},
   }
   critic = {**common, "class_name": "SEMLPModel"}

The standard ``critic`` keeps its state value invariant even when it shares the
actor's reflection rules. For a custom deterministic head such as
``obs_set="value"``, omit ``actions`` from its ``equivariance_cfg`` to keep the
output invariant. Including ``actions`` makes the output follow the action mirror.

For a vector ``x``, coordinate ``i`` reflects to
``signs[i] * x[permutation[i]]``. Applying the rule twice must recover the
input. Match the actual coordinate order of each TensorDict key. Each model
selects its keys using ``obs_groups``. Pairing within hidden layers requires
positive even total widths. Observation normalization defaults to off.
Enabling it merges the moments of each vector batch and its reflection.
Use the same reflection rules when restoring a checkpoint.

For SAC, replace the distribution and use an action-value critic.
Each critic output stays invariant when both observation and action reflect.
This applies to scalar values and to individual logits in categorical SAC.

.. code-block:: python

   sac_actor = {
       **actor,
       "distribution_cfg": {"class_name": "SquashedGaussianDistribution", "action_range": (-1.0, 1.0)},
   }
   sac_critic = {**common, "class_name": "QSEMLPModel"}

The actor ties the Gaussian scales for paired actions in PPO. In SAC the
scale head permutes without sign changes. Action intervals must map onto
each other under the configured signed permutation. Ordinary and SE models
can be mixed. Only SE components enforce reflection constraints.

For visual inputs, add an image key with ``{"flip": "horizontal"}`` to the
observation rules and include the key in the desired observation groups.
Use ``SECNNModel`` for actors and PPO critics and ``QSECNNModel`` for SAC critics.
For a 32 by 32 input the following encoder has aligned horizontal grids.

.. code-block:: python

   reflection["observations"]["depth"] = {"flip": "horizontal"}
   visual_groups = {"actor": ["policy", "depth"], "critic": ["policy", "privileged", "depth"]}
   encoder = {"output_channels": [16, 32], "kernel_size": [4, 3], "stride": 2, "norm": "none"}
   visual_actor = {**actor, "class_name": "SECNNModel", "cnn_cfg": encoder}
   visual_critic = {**critic, "class_name": "SECNNModel", "cnn_cfg": encoder}

Use even channel counts, ``norm="none"`` and flattened encoder outputs. A
horizontal sliding window must cover the same positions in reverse after
reflection. With symmetric padding, the remainder of
``(width + 2 * padding - dilation * (kernel_size - 1) - 1) % stride``
must be zero for each convolution and local pooling layer. Global average
and maximum pooling are supported.

For recurrent PPO, select ``SEGRUModel`` with vector observation groups.
Set ``rnn_hidden_dim`` to a positive even width. Hidden states exchange
adjacent coordinates without reversing time. SAC does not support recurrent
models. Export the deterministic actor through the runner's existing
``export_policy_to_jit`` and ``export_policy_to_onnx`` methods. Both paths
materialize standard layers. TorchScript keeps recurrent state internally
and exposes ``reset()``. ONNX takes ``h_in`` and returns ``h_out``.

These networks implement the mirror constraints from
`SWAP <https://arxiv.org/abs/2606.19928>`_ for actor-critic training.

CUDA execution
~~~~~~~~~~~~~~

For repeated, fixed-shape FP32 calls on one CUDA device, the SE modules
automatically reuse expanded weights during inference. SEGRU packs the
weights for cuDNN and supplies its own zero initial state only when the
caller omits the hidden state. SEMLP and SECNN capture the dense inference
path after three matching calls. Use standard optimizer steps or in-place
updates under ``torch.no_grad()`` so tensor version counters invalidate the
cache. Direct writes through ``.data`` bypass those counters.

With gradients enabled, the modules capture the forward and backward
computations separately, including the differentiable weight expansion.
Calls retain independent outputs. Reusing a module before backward can
require replaying a forward pass to restore its activations. Each module
keeps one training graph and one inference shape at most. Switching shapes
or streams can repeat the warm-up. Allow for capture time and extra CUDA
memory when comparing short workloads.

CPU, automatic mixed precision, distributed training, and
``torch.compile`` use the regular tensor implementation. When an outer CUDA
graph captures a module, it owns subsequent execution of that module
without nested replay. Exported policies continue to use standard layers.

``CudaGraphCallable`` releases inner caches after warm-up or capture. For
native PyTorch capture, enter the cleanup scope first so it exits after CUDA
finishes capturing, even if you only call ``replay()`` afterward.

.. code-block:: python

   import torch
   from rsl_rl.utils import CudaGraphCallable

   graph = torch.cuda.CUDAGraph()
   with CudaGraphCallable.capture_scope(), torch.cuda.graph(graph):
       output = model(x)
   graph.replay()

Without the scope, cleanup waits for the next uncaptured model call.

When switching a warmed-up model to compiled execution, use
``rsl_rl.utils.compile_model(model, "default")`` to release existing SE
caches, including those on nested modules. Calling ``torch.compile``
directly skips this cleanup.

Residual policies for SAC
~~~~~~~~~~~~~~~~~~~~~~~~~

To keep the FlashSAC residual layout, select the following networks on the
vector models shown above. The model supplies the input and output reflections,
including the action coordinates for each Q network.

.. code-block:: python

   sac_actor["network_cfg"] = {"class_name": "ResidualSEMLP", "hidden_dim": 128, "num_blocks": 2}
   sac_critic["network_cfg"] = {"class_name": "ResidualSEMLP", "hidden_dim": 256, "num_blocks": 2}
   sac_actor["obs_normalization"] = sac_critic["obs_normalization"] = False

Each block expands by a factor of four by default. Batch normalization combines
the moments of a batch and its mirror without materializing a doubled batch.
The final RMS normalization shares scales within each hidden pair. SAC projects
the expanded linear rows after optimizer updates. The residual network uses
its own input normalization and runs in the enclosing SAC CUDA graph when enabled.
