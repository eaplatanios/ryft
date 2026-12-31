//! Assignment of the warps of a block to roles.

use std::fmt::Debug;
use std::iter::once;
use std::ops::Range;

use crate::kernels::ptx::errors::Error;

/// Number of threads in a warp.
pub(super) const WARP_THREADS: u32 = 32;

/// Largest number of registers that a thread can have at launch. `ptxas` ignores a limit of 256 registers and chooses
/// the number itself. Requests of warpgroups can still reach 256.
const MAXIMUM_INITIAL_REGISTERS: u32 = 248;

/// Number of consecutive warps that share one register request.
pub(super) const WARPGROUP_WARPS: u32 = 4;

/// Assignment of the warps of a block to the roles of a kernel, with the resources that the launch reserves for them.
///
/// `R` is a type of the kernel author, usually an enum. Each role owns a contiguous range of warps, and its `Debug`
/// output names it in diagnostics. A kernel without a division of work uses [`WarpLayout::uniform`].
///
/// A warpgroup consists of four consecutive warps. [`Self::with_warpgroup_registers`] changes the number of registers
/// of each warpgroup before its roles start, so that warps with many live values can take registers from warps that
/// need few. All warps of a warpgroup execute the same request, even if they have different roles.
///
/// ```
/// # use ryft_cuda::kernels::ptx::WarpLayout;
/// #[derive(Copy, Clone, Debug, PartialEq, Eq)]
/// enum Role {
///     Compute,
///     Load,
///     Store,
/// }
///
/// let layout = WarpLayout::new()
///     .with_role(0..8, Role::Compute)
///     .with_role(8..9, Role::Load)
///     .with_role(9..12, Role::Store)
///     .with_initial_registers(168)
///     .with_warpgroup_registers([208, 208, 88]);
/// assert_eq!(layout.warps(Role::Compute), Some(0..8));
/// assert_eq!(layout.threads(), 384);
/// ```
#[derive(Clone, Debug)]
pub struct WarpLayout<R> {
    /// Roles with their warps, in the order of assignment.
    roles: Vec<(Range<u32>, R)>,

    /// Number of blocks that launch together and can access each other's shared memory.
    blocks_per_cluster: u32,

    /// Number of registers of each thread at launch, or [`None`] to leave the choice to the assembler.
    initial_registers: Option<u32>,

    /// Number of registers of each thread in each warpgroup, or no elements to keep the initial number.
    warpgroup_registers: Vec<u32>,
}

impl<R: Copy + Debug + PartialEq> WarpLayout<R> {
    /// Creates a layout of single-block clusters without any warps.
    pub fn new() -> Self {
        Self { roles: vec![], blocks_per_cluster: 1, initial_registers: None, warpgroup_registers: vec![] }
    }

    /// Assigns a contiguous range of warps to a role. Together the ranges must cover all warps from zero without
    /// overlap, and each role can appear once.
    pub fn with_role(mut self, warps: Range<u32>, role: R) -> Self {
        self.roles.push((warps, role));
        self
    }

    /// Launches this many blocks together so they can access each other's shared memory. The tests of this crate run
    /// clusters of one and two blocks on a GPU.
    pub fn with_blocks_per_cluster(self, blocks_per_cluster: u32) -> Self {
        Self { blocks_per_cluster, ..self }
    }

    /// Reserves this many registers for each thread at launch, which are at most 248.
    pub fn with_initial_registers(self, registers: u32) -> Self {
        Self { initial_registers: Some(registers), ..self }
    }

    /// Changes the number of registers of each thread in each warpgroup before the roles start. The request needs
    /// [`Self::with_initial_registers`] and must not exceed the registers that the block received at launch.
    pub fn with_warpgroup_registers(self, registers: impl Into<Vec<u32>>) -> Self {
        Self { warpgroup_registers: registers.into(), ..self }
    }

    /// Returns the warps of a role, or [`None`] if the layout does not assign it.
    pub fn warps(&self, role: R) -> Option<Range<u32>> {
        self.roles.iter().find(|(_, candidate)| *candidate == role).map(|(warps, _)| warps.clone())
    }

    /// Returns the number of threads in a block.
    pub fn threads(&self) -> u32 {
        self.roles.iter().map(|(warps, _)| warps.end).max().unwrap_or(0) * WARP_THREADS
    }

    /// Checks the layout and replaces the roles with their names.
    pub(super) fn validate(&self) -> Result<Assignments, Error> {
        let invalid = |message: String| Err(Error::InvalidLayout { message });

        let mut roles = self
            .roles
            .iter()
            .map(|(warps, role)| RoleAssignment { name: format!("{role:?}"), warps: warps.clone() })
            .collect::<Vec<_>>();
        roles.sort_by_key(|role| role.warps.start);

        let mut end = 0;
        for (index, role) in roles.iter().enumerate() {
            if role.warps.is_empty() {
                return invalid(format!("role `{}` owns no warps", role.name));
            }

            if role.warps.start != end {
                return invalid(format!(
                    "role `{}` starts at warp {}, but the preceding roles end at warp {}",
                    role.name, role.warps.start, end,
                ));
            }

            end = role.warps.end;

            if roles[..index].iter().any(|other| other.name == role.name) {
                return invalid(format!("role `{}` has more than one range of warps", role.name));
            }
        }

        // A block holds at most 1,024 threads.
        if !(1..=32).contains(&end) {
            return invalid(format!("a block needs between 1 and 32 warps, got {end}"));
        }

        if !(1..=8).contains(&self.blocks_per_cluster) {
            return invalid(format!("a cluster needs between 1 and 8 blocks, got {}", self.blocks_per_cluster));
        }

        if let Some(registers) = self.initial_registers
            && (!(24..=MAXIMUM_INITIAL_REGISTERS).contains(&registers) || registers % 8 != 0)
        {
            return invalid(format!(
                "{registers} registers at launch are not a multiple of 8 between 24 and {MAXIMUM_INITIAL_REGISTERS}",
            ));
        }

        for registers in &self.warpgroup_registers {
            if !(24..=256).contains(registers) || registers % 8 != 0 {
                return invalid(format!("{registers} registers are not a multiple of 8 between 24 and 256"));
            }
        }

        let assignments = Assignments {
            roles,
            blocks_per_cluster: self.blocks_per_cluster,
            initial_registers: self.initial_registers,
            warpgroup_registers: self.warpgroup_registers.clone(),
        };

        assignments.validate_registers()?;
        Ok(assignments)
    }
}

impl WarpLayout<()> {
    /// Creates a layout in which all warps of the block execute the same program.
    pub fn uniform(warps: u32) -> Self {
        Self::new().with_role(0..warps, ())
    }
}

impl<R: Copy + Debug + PartialEq> Default for WarpLayout<R> {
    fn default() -> Self {
        Self::new()
    }
}

/// Name and warps of one role.
#[derive(Clone, Debug)]
pub(super) struct RoleAssignment {
    /// Debug output of the author's role.
    name: String,

    /// Warps of the role.
    warps: Range<u32>,
}

impl RoleAssignment {
    /// Returns the name of the role.
    pub(super) fn name(&self) -> &str {
        &self.name
    }

    /// Returns the warps of the role.
    pub(super) fn warps(&self) -> Range<u32> {
        self.warps.clone()
    }

    /// Returns the number of threads in the warps of the role.
    pub(super) fn threads(&self) -> u32 {
        self.warps.len() as u32 * WARP_THREADS
    }
}

/// Valid layout with roles in the order of their warps.
#[derive(Clone, Debug)]
pub(super) struct Assignments {
    /// Roles in the order of their warps, which cover the block without gaps.
    roles: Vec<RoleAssignment>,

    /// Number of blocks in a cluster.
    blocks_per_cluster: u32,

    /// Number of registers of each thread at launch, if fixed.
    initial_registers: Option<u32>,

    /// Number of registers of each thread in each warpgroup, or no elements to keep the initial number.
    warpgroup_registers: Vec<u32>,
}

impl Assignments {
    /// Returns the roles in the order of their warps.
    pub(super) fn roles(&self) -> &[RoleAssignment] {
        &self.roles
    }

    /// Returns the number of threads in a block.
    pub(super) fn threads(&self) -> u32 {
        self.warps() * WARP_THREADS
    }

    /// Returns the number of blocks in a cluster.
    pub(super) fn blocks_per_cluster(&self) -> u32 {
        self.blocks_per_cluster
    }

    /// Returns the number of registers of each thread at launch, if fixed.
    pub(super) fn initial_registers(&self) -> Option<u32> {
        self.initial_registers
    }

    /// Returns the number of registers of each thread in each warpgroup, or no elements without such requests.
    pub(super) fn warpgroup_registers(&self) -> &[u32] {
        &self.warpgroup_registers
    }

    /// Splits the roles into the smallest groups whose warps fill complete warpgroups.
    ///
    /// All warps of a group execute one register request before they separate into roles, because every warp of a
    /// warpgroup must execute the same instruction. Without requests, all roles form a single group.
    pub(super) fn groups(&self) -> Vec<Range<usize>> {
        if self.warpgroup_registers.is_empty() {
            return once(0..self.roles.len()).collect();
        }

        let mut groups = Vec::new();
        let mut start = 0;
        for (index, role) in self.roles.iter().enumerate() {
            if role.warps.end.is_multiple_of(WARPGROUP_WARPS) {
                groups.push(start..index + 1);
                start = index + 1;
            }
        }

        groups
    }

    /// Returns the register request of a group that [`Self::groups`] returned, if any.
    pub(super) fn group_registers(&self, group: &Range<usize>) -> Option<u32> {
        let warpgroup = self.roles[group.start].warps.start / WARPGROUP_WARPS;
        self.warpgroup_registers.get(warpgroup as usize).copied()
    }

    /// Returns the number of warps in a block.
    fn warps(&self) -> u32 {
        self.roles.last().map_or(0, |role| role.warps.end)
    }

    /// Checks that the register requests are complete, consistent within each group and covered by the launch.
    fn validate_registers(&self) -> Result<(), Error> {
        let invalid = |message: String| Err(Error::InvalidLayout { message });
        if self.warpgroup_registers.is_empty() {
            return Ok(());
        }

        let Some(initial) = self.initial_registers else {
            return invalid("register requests of warpgroups need an initial number of registers".to_string());
        };

        let warps = self.warps();
        let count = self.warpgroup_registers.len() as u32;
        if warps != count * WARPGROUP_WARPS {
            return invalid(format!(
                "{} register requests need {} warps, got {}",
                count,
                count * WARPGROUP_WARPS,
                warps,
            ));
        }

        // Registers move between the warpgroups of a block, so growing requests can only use what others release.
        let requested = self.warpgroup_registers.iter().sum::<u32>();
        if requested > initial * count {
            return invalid(format!(
                "the warpgroups request {} registers per thread in total, but the launch provides {}",
                requested,
                initial * count,
            ));
        }

        for group in self.groups() {
            let warps = self.roles[group.start].warps.start..self.roles[group.end - 1].warps.end;
            let requests = &self.warpgroup_registers
                [(warps.start / WARPGROUP_WARPS) as usize..(warps.end / WARPGROUP_WARPS) as usize];
            if requests.iter().any(|registers| *registers != requests[0]) {
                let names = self.roles[group].iter().map(|role| format!("`{}`", role.name)).collect::<Vec<_>>();
                return invalid(format!(
                    "warps {}..{} of {} span warpgroups with different register requests {:?}",
                    warps.start,
                    warps.end,
                    names.join(", "),
                    requests,
                ));
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::slice::from_ref;

    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn test_warp_layout_warps() {
        let layout = WarpLayout::new().with_role(8..9, "Load").with_role(0..8, "Compute");
        assert_eq!(layout.warps("Load"), Some(8..9));
        assert_eq!(layout.warps("Store"), None);
        assert_eq!(layout.threads(), 288);
        assert_eq!(WarpLayout::uniform(4).warps(()), Some(0..4));
    }

    #[test]
    fn test_warp_layout_validate() {
        let roles = |ranges: &[(Range<u32>, char)]| {
            ranges
                .iter()
                .cloned()
                .fold(WarpLayout::new(), |layout, (warps, role)| layout.with_role(warps, role))
        };
        let error = |layout: WarpLayout<char>| layout.validate().unwrap_err().to_string();

        let assignments = roles(&[(1..4, 'b'), (0..1, 'a')]).with_blocks_per_cluster(2).validate().unwrap();
        assert_eq!(assignments.roles().iter().map(RoleAssignment::name).collect::<Vec<_>>(), ["'a'", "'b'"]);
        assert_eq!(assignments.threads(), 128);
        assert_eq!(assignments.blocks_per_cluster(), 2);

        assert_eq!(error(roles(&[])), "a block needs between 1 and 32 warps, got 0");
        assert_eq!(error(roles(&[(0..33, 'a')])), "a block needs between 1 and 32 warps, got 33");
        assert_eq!(error(roles(&[(0..0, 'a')])), "role `'a'` owns no warps");
        assert_eq!(
            error(roles(&[(0..2, 'a'), (3..4, 'b')])),
            "role `'b'` starts at warp 3, but the preceding roles end at warp 2",
        );
        assert_eq!(
            error(roles(&[(0..2, 'a'), (1..4, 'b')])),
            "role `'b'` starts at warp 1, but the preceding roles end at warp 2",
        );
        assert_eq!(error(roles(&[(0..2, 'a'), (2..4, 'a')])), "role `'a'` has more than one range of warps");
        assert_eq!(
            error(roles(&[(0..1, 'a')]).with_blocks_per_cluster(9)),
            "a cluster needs between 1 and 8 blocks, got 9",
        );
        assert_eq!(
            error(roles(&[(0..1, 'a')]).with_initial_registers(100)),
            "100 registers at launch are not a multiple of 8 between 24 and 248",
        );
        assert_eq!(
            error(roles(&[(0..1, 'a')]).with_initial_registers(256)),
            "256 registers at launch are not a multiple of 8 between 24 and 248",
        );
    }

    #[test]
    fn test_assignments_groups() {
        let layout = WarpLayout::new().with_role(0..4, 'a').with_role(4..5, 'b').with_role(5..12, 'c');
        assert_eq!(layout.validate().unwrap().groups(), from_ref(&(0..3)));

        let layout = layout.with_initial_registers(128).with_warpgroup_registers([192, 96, 96]);
        let assignments = layout.validate().unwrap();
        assert_eq!(assignments.groups(), [0..1, 1..3]);
        assert_eq!(assignments.group_registers(&(0..1)), Some(192));
        assert_eq!(assignments.group_registers(&(1..3)), Some(96));
    }

    #[test]
    fn test_assignments_validate_registers() {
        let layout = || WarpLayout::new().with_role(0..3, 'a').with_role(3..8, 'b');
        let error = |layout: WarpLayout<char>| layout.validate().unwrap_err().to_string();
        assert_eq!(
            error(layout().with_warpgroup_registers([64, 64])),
            "register requests of warpgroups need an initial number of registers",
        );
        assert_eq!(
            error(layout().with_initial_registers(64).with_warpgroup_registers([64, 100])),
            "100 registers are not a multiple of 8 between 24 and 256",
        );
        assert_eq!(
            error(layout().with_initial_registers(64).with_warpgroup_registers([64])),
            "1 register requests need 4 warps, got 8",
        );
        assert_eq!(
            error(layout().with_initial_registers(64).with_warpgroup_registers([72, 64])),
            "the warpgroups request 136 registers per thread in total, but the launch provides 128",
        );
        assert_eq!(
            error(layout().with_initial_registers(64).with_warpgroup_registers([72, 56])),
            "warps 0..8 of `'a'`, `'b'` span warpgroups with different register requests [72, 56]",
        );
    }
}
