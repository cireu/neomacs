//! 仅在单元测试构建时将 `main.rs` 暴露为库目标，彻底消除生产 `--bin neomacs` 构建时将 2.2 万行宿主代码重复编译两遍的开销。
#[cfg(test)]
#[path = "main.rs"]
pub mod startup;
